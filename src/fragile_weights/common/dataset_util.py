"""Shared Hugging Face dataset selection and streaming-cache helpers."""

import errno
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, overload

from datasets import Dataset, IterableDataset, load_from_disk

from fragile_weights.common.dataloader_params import DataloaderParams
from fragile_weights.common.util import log


def streaming_cache_path(params: DataloaderParams) -> Path:
    """Return the deterministic cache path for a bounded dataset subset."""

    cache_key = json.dumps(
        {
            "version": 1,
            "path": params.path,
            "name": getattr(params, "name", None),
            "split": params.split,
            "streaming": params.streaming,
            "offset": params.offset,
            "n_samples": params.n_samples,
            "seed": params.seed,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(cache_key.encode()).hexdigest()[:20]
    return params.streaming_cache_dir / "dataset_subsets" / digest


def load_streaming_dataset_cache(params: DataloaderParams) -> Dataset | None:
    """Load a previously materialized subset before contacting its source."""

    cache_path = streaming_cache_path(params)
    if not cache_path.exists():
        return None
    log.info("loading materialized streaming dataset from %s", cache_path)
    cached = load_from_disk(cache_path)
    if not isinstance(cached, Dataset):
        raise TypeError(f"expected cached Dataset, got {type(cached).__name__}")
    return cached


def materialize_streaming_dataset(
    dataset: Dataset | IterableDataset,
    params: DataloaderParams,
) -> Dataset:
    """Materialize and persist a bounded subset for repeatable local iteration."""

    if params.n_samples is None:
        raise ValueError(
            "streaming datasets require n_samples so the full dataset "
            "is not materialized"
        )

    cached = load_streaming_dataset_cache(params)
    if cached is not None:
        return cached

    cache_path = streaming_cache_path(params)
    log.info("materializing dataset subset at %s", cache_path)
    if isinstance(dataset, Dataset):
        materialized = dataset
    else:
        rows: list[dict[str, Any]] = list(dataset)
        materialized = Dataset.from_list(rows, features=dataset.features)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{cache_path.name}-", dir=cache_path.parent)
    )
    temporary_dataset = temporary_root / "dataset"
    try:
        materialized.save_to_disk(temporary_dataset)
        try:
            temporary_dataset.replace(cache_path)
        except OSError as error:
            # Another process populated the same deterministic cache concurrently.
            # Linux reports ENOTEMPTY when replacing a populated directory.
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)

    cached = load_streaming_dataset_cache(params)
    return cached if cached is not None else materialized


@overload
def select_samples(dataset: Dataset, params: DataloaderParams) -> Dataset: ...


@overload
def select_samples(
    dataset: IterableDataset, params: DataloaderParams
) -> IterableDataset: ...


def select_samples(
    dataset: Dataset | IterableDataset,
    params: DataloaderParams,
) -> Dataset | IterableDataset:
    """Select a deterministic bounded range from map or streaming datasets."""

    if params.n_samples is not None and params.n_samples < 0:
        raise ValueError("n_samples cannot be negative")

    if isinstance(dataset, IterableDataset):
        if params.offset is not None:
            dataset = dataset.skip(max(0, params.offset))
        elif params.n_samples is not None:
            dataset = dataset.shuffle(seed=params.seed)
        if params.n_samples is not None:
            dataset = dataset.take(params.n_samples)
        return dataset

    if params.offset is not None:
        start = max(0, params.offset)
        if start >= len(dataset):
            raise ValueError(f"dataset offset {start} is beyond {len(dataset)} rows")
        end = (
            len(dataset)
            if params.n_samples is None
            else min(len(dataset), start + params.n_samples)
        )
        return dataset.select(range(start, end))

    if params.n_samples is not None:
        dataset = dataset.shuffle(seed=params.seed)
        return dataset.select(range(min(len(dataset), params.n_samples)))

    return dataset
