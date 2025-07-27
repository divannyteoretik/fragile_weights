from torch.utils.data import DataLoader
import torch
import numpy as np
import dataclasses
import os
import enum

import logging

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(module)s %(funcName)s %(message)s",
)
log = logging.getLogger(__name__)


def convert_to_serializable(obj, chunk_size=100):
    if isinstance(obj, (enum.Enum, enum.Flag)):
        # int value is not interpretable, but we can easily restore the original value
        # via EnumClass(int_value) when necessary
        res = obj.value  # TODO: add str() somewhere?
        return res
    elif isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj = obj.cpu()
        return obj.item() if obj.numel() == 1 else obj.tolist()
    elif isinstance(obj, np.ndarray):
        return obj.item() if obj.size == 1 else obj.tolist()
    # process lists and dicts in chunks
    elif isinstance(obj, (list, tuple)):
        result = []
        for i in range(0, len(obj), chunk_size):
            chunk = obj[i : i + chunk_size]
            for x in chunk:
                result.append(convert_to_serializable(x))
            del chunk
        return result
    elif isinstance(obj, dict):
        result = {}
        items = list(obj.items())
        for i in range(0, len(items), chunk_size):
            chunk = items[i : i + chunk_size]
            for k, v in chunk:
                if isinstance(k, (enum.Enum, enum.Flag)):
                    k = k.value
                result[k] = convert_to_serializable(v)
            del chunk
        return result
    elif dataclasses.is_dataclass(obj):
        # to_dict() comsumes **a lot** of memory (it takes it all), so we process it manually
        result = {}
        fields = dataclasses.fields(obj)
        for i in range(0, len(fields), chunk_size):
            chunk = fields[i : i + chunk_size]
            for field in chunk:
                value = getattr(obj, field.name)
                result[field.name] = convert_to_serializable(value)
        del obj
        return result
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif callable(obj):
        return obj.__name__
    else:
        raise TypeError(f"Unsupported type: {type(obj)}")


def argmax_multidim(arr):
    if isinstance(arr, torch.Tensor):
        argmax_flattened = torch.argmax(arr.abs().flatten())
        return tuple(map(int, torch.torch.unravel_index(argmax_flattened, arr.shape)))
    elif isinstance(arr, np.ndarray):
        argmax_flattened = np.argmax(arr.abs().flatten())
        return tuple(map(int, np.unravel_index(argmax_flattened, arr.shape)))
    else:
        raise ValueError(f"Unsupported type: {type(arr)}")


def get_maxtoken_data(activations, inputs=None):
    activations_argmax = argmax_multidim(activations)
    # log.info(f"{name} activations_argmax: {activations_argmax}")
    # log.info(f"inputs shape: {inputs.shape}")
    # log.info(f"activations shape: {activations.shape}")
    if len(activations.shape) == 3:
        # mlp layer (MLP_UP, MLP_DOWN, MLP_GATE)
        token_argmax = activations_argmax[1]
        activations = activations[:, token_argmax, :]
        if inputs is not None:
            inputs = inputs[:, token_argmax, :]
    elif len(activations.shape) == 2:
        # attention layer (ATTN_K, ATTN_Q, ATTN_V)
        token_argmax = activations_argmax[0]
        activations = activations[token_argmax, :]
        if inputs is not None:
            inputs = inputs[token_argmax, :]
    else:
        # attention layernorm (ATTN_K_NORM/ATTN_Q_NORM)
        pass

    if inputs is not None:
        return activations, inputs
    else:
        return activations


def collate_fn_codeparrot(batch, tokenizer):
    # Move the collate function logic here
    # This should contain the same logic that was inside get_collate_fn_codeparrot
    texts = [item["text"] for item in batch]
    encodings = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    return encodings


def get_collate_fn_codeparrot(tokenizer):
    return lambda batch: collate_fn_codeparrot(batch, tokenizer)


def compute_perplexity(
    model, tokenizer, dataset, batch_size=2, max_length=512, add_start_token=True
):
    if "content" in dataset.column_names:
        data = dataset["content"]
    else:
        data = dataset["text"]
    if hasattr(model, "device"):
        device = model.device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # if batch_size > 1 (which generally leads to padding being required), and
    # if there is not an already assigned pad_token, assign an existing
    # special token to also be the padding token
    if tokenizer.pad_token is None and batch_size > 1:
        existing_special_tokens = list(tokenizer.special_tokens_map_extended.values())
        # check that the model already has at least one special token defined
        assert len(existing_special_tokens) > 0, (
            "If batch_size > 1, model must have at least one special token to use for padding. Please use a different model or set batch_size=1."
        )
        # assign one of the special tokens to also be the pad token
        tokenizer.add_special_tokens({"pad_token": existing_special_tokens[0]})

    if add_start_token and max_length:
        # leave room for <BOS> token to be added:
        # assert (
        #     tokenizer.bos_token is not None
        # ), "Input model must already have a BOS token if using add_start_token=True. Please use a different model, or set add_start_token=False"
        max_tokenized_len = max_length - 1
        if tokenizer.bos_token is None:
            log.warning("tokenizer.bos_token is None, setting add_start_token=False")
            add_start_token = False
    else:
        max_tokenized_len = max_length

    encodings = tokenizer(
        data,
        add_special_tokens=False,
        padding=True,
        truncation=True if max_tokenized_len else False,
        max_length=max_tokenized_len,
        return_tensors="pt",
        return_attention_mask=True,
    ).to(device)

    encoded_texts = encodings["input_ids"]
    attn_masks = encodings["attention_mask"]

    # check that each input is long enough:
    if add_start_token:
        assert torch.all(torch.ge(attn_masks.sum(1), 1)), (
            "Each input text must be at least one token long."
        )
    else:
        assert torch.all(torch.ge(attn_masks.sum(1), 2)), (
            "When add_start_token=False, each input text must be at least two tokens long. Run with add_start_token=True if inputting strings of only one token, and remove all empty input strings."
        )

    ppls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    total_loss = np.float64(0.0)
    n_tokens = np.int64(0)
    for start_index in range(0, len(encoded_texts), batch_size):
        end_index = min(start_index + batch_size, len(encoded_texts))
        encoded_batch = encoded_texts[start_index:end_index]
        attn_mask = attn_masks[start_index:end_index]

        if add_start_token:
            bos_tokens_tensor = torch.tensor(
                [[tokenizer.bos_token_id]] * encoded_batch.size(dim=0)
            ).to(device)
            encoded_batch = torch.cat([bos_tokens_tensor, encoded_batch], dim=1)
            attn_mask = torch.cat(
                [
                    torch.ones(bos_tokens_tensor.size(), dtype=torch.int64).to(device),
                    attn_mask,
                ],
                dim=1,
            )

        labels = encoded_batch

        with torch.no_grad():
            out_logits = model(encoded_batch, attention_mask=attn_mask).logits

        shift_logits = out_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_attention_mask_batch = attn_mask[..., 1:].contiguous()

        loss_batch = (
            loss_fct(shift_logits.transpose(1, 2), shift_labels)
            * shift_attention_mask_batch
        ).sum(1)
        total_loss += loss_batch.sum().cpu().numpy()
        n_tokens += shift_attention_mask_batch.sum().cpu().numpy()
    return np.exp(total_loss / n_tokens)


def compute_perplexity_dataloader(
    model,
    tokenizer,
    dataset,
    dataset_fields,
    max_length=512,
    batch_size=2,
    n_dataloader_workers=2,
):
    def collate_fn(batch):
        texts = [item[dataset_fields] for item in batch]
        encodings = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
        )
        return encodings

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=n_dataloader_workers,
    )
    total_loss = np.float64(0.0)
    n_tokens = np.int64(0)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    with torch.no_grad():
        for batch in dataloader:
            if hasattr(model, "device"):
                batch = {k: v.to(model.device) for k, v in batch.items()}
            batch["labels"] = batch["input_ids"]  # .clone() # do we need "clone"?
            # outputs = model(**batch)
            outputs = model(batch["input_ids"], labels=batch["input_ids"])
            log.debug(f"batch size: {batch['input_ids'].size(0)}")
            shift_logits = outputs.logits[..., :-1, :]  # .contiguous()
            shift_labels = batch["input_ids"][..., 1:]  # .contiguous()
            shift_attention_mask_batch = batch["attention_mask"][
                ..., 1:
            ]  # .contiguous()

            loss = (
                loss_fn(shift_logits.transpose(1, 2), shift_labels)
                * shift_attention_mask_batch
            ).sum(1)  # / shift_attention_mask_batch.sum(1)
            total_loss += loss.sum().cpu().numpy()
            n_tokens += shift_attention_mask_batch.sum().cpu().numpy()

    log.debug(f"total_loss: {total_loss}")
    log.debug(f"n_tokens: {n_tokens}")
    return np.exp(total_loss / n_tokens)
