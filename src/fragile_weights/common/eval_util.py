from __future__ import annotations

import time
from collections.abc import Iterable
from functools import partial

import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, default_collate
from transformers import PreTrainedTokenizer

from fragile_weights.common.dataset_params import LLMDatasetParams
from fragile_weights.common.lm_eval_cached import eval_tasks_cached
from fragile_weights.common.util import log

LLM_DATASET_CACHE = {}
LLM_RAW_DATASET_CACHE = {}

LLMBatch = dict[str, torch.Tensor]


def _collate_llm_batch(
    samples: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device | str,
) -> LLMBatch:
    input_ids, attention_mask = default_collate(samples)
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
    }


def _get_llm_input_device(model: nn.Module) -> torch.device:
    """Return the device that consumes an LLM's token inputs."""
    get_embeddings = getattr(model, "get_input_embeddings", None)
    embeddings = get_embeddings() if callable(get_embeddings) else None
    if embeddings is not None:
        return embeddings.weight.device
    return next(model.parameters()).device


def make_llm_dataloader(
    model: nn.Module,
    inputs: tuple[torch.Tensor, torch.Tensor],
    batch_size: int,
) -> DataLoader:
    return DataLoader(
        TensorDataset(*inputs),
        batch_size=batch_size,
        collate_fn=partial(
            _collate_llm_batch,
            device=_get_llm_input_device(model),
        ),
    )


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


# Copyright 2022 The HuggingFace Datasets Authors and the current dataset
# script contributor.
# Licensed under the Apache License, Version 2.0.
#
# This implementation has been modified for dataset loading, caching,
# preprocessing, and deferred device placement.
# adapted from https://github.com/huggingface/evaluate/blob/7fa754cc38c523b69054c67b8c3b8e3f4962fbf6/measurements/perplexity/perplexity.py
def build_llm_inputs(
    tokenizer,
    dsp: LLMDatasetParams,
    cache=True,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_data = get_llm_dataset(dsp, cache=cache)[dsp.column]
    data = [x for x in raw_data if isinstance(x, str) and x.strip()]
    # Apply character truncation *before* tokenizer invocation. At the default
    # cap this leaves ample context for max_length while bounding preprocessing
    # time for source-code repositories and generated minified files.
    max_text_chars = dsp.max_text_chars
    if max_text_chars is None and dsp.max_length:
        max_text_chars = max(4_096, 16 * dsp.max_length)
    if max_text_chars is not None:
        n_truncated = sum(len(text) > max_text_chars for text in data)
        if n_truncated:
            log.info(
                "truncating %d/%d input documents to %d characters before tokenization",
                n_truncated,
                len(data),
                max_text_chars,
            )
        data = [text[:max_text_chars] for text in data]
    if len(data) < len(raw_data):
        log.warning(
            f"Filtered out {len(raw_data) - len(data)} non-string/empty "
            f"rows from `{dsp.column}`."
        )
    if len(data) == 0:
        raise ValueError(f"No valid text rows found in dataset field `{dsp.column}`.")

    # if batch_size > 1 (which generally leads to padding being required), and
    # if there is not an already assigned pad_token, assign an existing
    # special token to also be the padding token
    # WARNING: we assume batch_size > 1
    if tokenizer.pad_token is None:  # and batch_size > 1:
        if hasattr(tokenizer, "special_tokens_map_extended"):
            raw_special = list(tokenizer.special_tokens_map_extended.values())
        else:
            stm = getattr(tokenizer, "special_tokens_map", None) or {}
            raw_special = list(stm.values())
        existing_special_tokens = [t for t in raw_special if t is not None]
        if (
            not existing_special_tokens
            and getattr(tokenizer, "eos_token", None) is not None
        ):
            existing_special_tokens = [tokenizer.eos_token]

        # check that the model already has at least one special token defined
        assert len(existing_special_tokens) > 0, (
            "If batch_size > 1, model must have at least one special token to use for "
            "padding. Please use a different model or set batch_size=1."
        )
        # assign one of the special tokens to also be the pad token
        tokenizer.add_special_tokens({"pad_token": existing_special_tokens[0]})

    add_start_token = dsp.add_start_token
    if add_start_token and dsp.max_length:
        # leave room for <BOS> token to be added:
        # assert (
        #     tokenizer.bos_token is not None
        # ), "Input model must already have a BOS token if using add_start_token=True. "
        # "Please use a different model, or set add_start_token=False"
        max_tokenized_len = dsp.max_length - 1
        if tokenizer.bos_token is None:
            log.warning("tokenizer.bos_token is None, setting add_start_token=False")
            add_start_token = False
    else:
        max_tokenized_len = dsp.max_length

    log.info(
        "tokenizing %d documents (max_length=%s, max_text_chars=%s)",
        len(data),
        max_tokenized_len,
        max_text_chars,
    )
    encodings = tokenizer(
        data,
        add_special_tokens=False,
        padding=True,
        truncation=True if max_tokenized_len else False,
        max_length=max_tokenized_len,
        return_tensors="pt",
        return_attention_mask=True,
    )

    encoded_texts = encodings["input_ids"]
    attn_masks = encodings["attention_mask"]

    if add_start_token:
        bos_tokens_tensor = torch.tensor(
            [[tokenizer.bos_token_id]] * encoded_texts.size(dim=0)
        )
        encoded_texts = torch.cat([bos_tokens_tensor, encoded_texts], dim=1)
        attn_masks = torch.cat(
            [
                torch.ones(bos_tokens_tensor.size(), dtype=torch.int64),
                attn_masks,
            ],
            dim=1,
        )

    # check that each input is long enough:
    if add_start_token:
        assert torch.all(torch.ge(attn_masks.sum(1), 1)), (
            "Each input text must be at least one token long."
        )
    else:
        assert torch.all(torch.ge(attn_masks.sum(1), 2)), (
            "When add_start_token=False, each input text must be at least two tokens "
            "long. Run with add_start_token=True if inputting strings of only one token"
            ", and remove all empty input strings."
        )

    return encoded_texts, attn_masks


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
    tokenizer: PreTrainedTokenizer,
    dsp: LLMDatasetParams,
    batch_size: int,
    cache=True,
):
    inputs = build_llm_inputs(tokenizer, dsp, cache=cache)
    batches = make_llm_dataloader(model, inputs, batch_size)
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
