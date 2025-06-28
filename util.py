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


def convert_to_primitive(obj, chunk_size=100):
    if isinstance(obj, (enum.Enum, enum.Flag)):
        return obj.value  # TODO: use str() instead?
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
                result.append(convert_to_primitive(x))
            del chunk
        return result
    elif isinstance(obj, dict):
        result = {}
        items = list(obj.items())
        for i in range(0, len(items), chunk_size):
            chunk = items[i : i + chunk_size]
            for k, v in chunk:
                result[k] = convert_to_primitive(v)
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
                result[field.name] = convert_to_primitive(value)
        del obj
        return result
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        raise TypeError(f"Unsupported type: {type(obj)}")


def get_collate_fn_codeparrot(tokenizer):
    def collate_fn(batch):
        texts = [item["content"] for item in batch]
        encodings = tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        # Labels = input_ids for causal LM
        encodings["labels"] = encodings["input_ids"].clone()
        return encodings

    return collate_fn


def compute_perplexity(model, dataset, collate_fn):
    dataloader = DataLoader(
        dataset,
        batch_size=2,  # Tune based on GPU memory
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,  # Increase if CPU has more cores
    )

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            # batch = {k: v.to(model.device) for k, v in batch.items()}
            batch = {k: v for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            # Approximate: batch loss is averaged per example, multiply by # tokens
            total_loss += loss.item() * batch["input_ids"].size(0)
            total_tokens += batch["input_ids"].size(0)
            log.debug(f"Batch loss: {loss.item()}")

    avg_loss = total_loss / total_tokens
    log.debug(f"Average loss: {avg_loss}")
    perplexity = np.exp(avg_loss)

    return perplexity
