from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase

from fragile_weights.common.dataset_params import LLMDatasetParams
from fragile_weights.common.lm_eval_cached import eval_tasks_cached
from fragile_weights.common.util import log

LLM_DATASET_CACHE = {}
LLM_RAW_DATASET_CACHE = {}

LLMBatch = dict[str, torch.Tensor]


def get_llm_input_device(model: nn.Module) -> torch.device:
    """Return the device that consumes an LLM's token inputs."""
    get_embeddings = getattr(model, "get_input_embeddings", None)
    embeddings = get_embeddings() if callable(get_embeddings) else None
    if embeddings is not None:
        return embeddings.weight.device
    return next(model.parameters()).device


def get_llm_dataset(
    dsp: LLMDatasetParams,
    cache=True,
):
    if cache and dsp in LLM_DATASET_CACHE:
        return LLM_DATASET_CACHE[dsp]

    raw_key = (dsp.path, dsp.config, dsp.column, dsp.split)
    if cache and raw_key in LLM_RAW_DATASET_CACHE:
        dataset = LLM_RAW_DATASET_CACHE[raw_key]
    else:
        log.info(f"loading dataset: {dsp=}")
        dataset = load_dataset(path=dsp.path, config=dsp.config)[dsp.split]
        log.info(f"dataset: {dataset}")
        if cache:
            LLM_RAW_DATASET_CACHE[raw_key] = dataset
    if dsp.offset is not None:
        start = max(0, dsp.offset)
        end = (
            dataset.num_rows
            if dsp.n_samples is None
            else min(dataset.num_rows, start + dsp.n_samples)
        )
        if start >= dataset.num_rows:
            raise ValueError(
                f"dataset offset {start} is beyond {dataset.num_rows} rows"
            )
        dataset = dataset.select(range(start, end))
    elif dsp.n_samples is not None:
        # Deterministic sampled regime when no explicit contiguous offset was
        # requested. Persisting DatasetParams reproduces the selected row order.
        dataset = dataset.shuffle(seed=dsp.seed).select(
            range(min(dataset.num_rows, dsp.n_samples))
        )
    if dsp.n_samples is not None and dataset.num_rows < dsp.n_samples:
        log.warning(
            "requested %d samples but selected only %d",
            dsp.n_samples,
            dataset.num_rows,
        )

    if cache:
        LLM_DATASET_CACHE[dsp] = dataset

    return dataset


def _ensure_pad_token(tokenizer: PreTrainedTokenizerBase) -> None:
    if tokenizer.pad_token is not None:
        return
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        return
    if tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token
        return
    raise ValueError("tokenizer has no pad/eos/unk token to use for padding")


def make_llm_padded_dataloader(
    dsp: LLMDatasetParams,
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int,
    device: torch.device | str | None = None,
) -> DataLoader:
    _ensure_pad_token(tokenizer)
    dataset = get_llm_dataset(dsp)

    def tokenize(batch):
        encodings = tokenizer(
            batch[dsp.column],
            add_special_tokens=False,
            truncation=bool(dsp.max_length),
            max_length=dsp.max_length,
        )
        if tokenizer.bos_token_id is not None:
            encodings["input_ids"] = [
                [tokenizer.bos_token_id, *input_ids]
                for input_ids in encodings["input_ids"]
            ]
            encodings["attention_mask"] = [
                [1, *attention_mask] for attention_mask in encodings["attention_mask"]
            ]
        return encodings

    ds = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    def collate(samples):
        batch = collator(samples)
        return (
            batch
            if device is None
            else {name: value.to(device) for name, value in batch.items()}
        )

    return DataLoader(ds, batch_size=batch_size, collate_fn=collate)


def llm_loss_and_tokens(
    model: nn.Module, input_data: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, int]:
    output = model(**input_data)
    logits = output.logits[..., :-1, :].contiguous()
    labels = input_data["input_ids"][..., 1:].contiguous()
    valid = input_data["attention_mask"][..., 1:].bool().contiguous()
    flat_valid = valid.reshape(-1)
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1])[flat_valid],
        labels.reshape(-1)[flat_valid],
        reduction="sum",
    )
    return loss, int(flat_valid.sum())


def llm_loss(model: nn.Module, input_data: dict[str, torch.Tensor]) -> torch.Tensor:
    return llm_loss_and_tokens(model, input_data)[0]


def perplexity(model: nn.Module, batches: Iterable[LLMBatch]):
    with torch.inference_mode():
        total_loss = np.float64(0.0)
        total_tokens = np.int64(0)

        for batch in batches:
            loss, n_tokens = llm_loss_and_tokens(model, batch)
            total_loss += float(loss)
            total_tokens += n_tokens

        return np.exp(total_loss / total_tokens)


def compute_perplexity(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    dsp: LLMDatasetParams,
    batch_size: int,
    cache=True,
):
    batches = make_llm_padded_dataloader(
        dsp,
        tokenizer,
        batch_size,
        device=get_llm_input_device(model),
    )
    return perplexity(model, batches)


def eval_ppl_and_acc(
    model,
    tokenizer,
    n_samples,
    acc_tasks: list[str],
    ppl_tasks: list[LLMDatasetParams],
    batch_size: int,
):
    log.info("performing evaluation")
    start_time = time.time()
    ppl_results = {}
    for task in ppl_tasks:
        ppl_results[task.path] = compute_perplexity(
            model, tokenizer, dsp=task, batch_size=batch_size
        )

    log.info(f"============= ppl_results: {ppl_results}")
    mean_ppl = sum(ppl_results.values()) / len(ppl_results)
    log.info(f"============= mean_ppl: {mean_ppl}")

    mean_acc = None
    acc_results = {}
    acc_results_short = {}
    if acc_tasks:
        acc_results = eval_tasks_cached(model, acc_tasks, limit=n_samples)
        acc_results_short = {
            t: acc_results["results"][t]["acc,none"] for t in acc_tasks
        }
        mean_acc = sum(acc_results_short.values()) / len(acc_results_short)
    res_short = {
        "ppl": mean_ppl,
        "acc": acc_results_short,
    }
    log.info(f"============= mean_acc: {mean_acc}")
    end_time = time.time()
    log.info(f"============= eval time: {end_time - start_time} seconds")
    log.info(f"============= eval results summary: {res_short}")

    res = {
        "ppl": ppl_results,
        "acc": acc_results,
    }
    return res
