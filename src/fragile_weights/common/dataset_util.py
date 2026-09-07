"""Shared Hugging Face dataset selection and streaming-cache helpers."""

import errno
import hashlib
import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, overload

from datasets import Dataset, IterableDataset, load_from_disk

from fragile_weights.common.dataloader_params import DataloaderParams
from fragile_weights.common.util import log


def _selection_range(params: DataloaderParams) -> tuple[int, int] | None:
    if params.n_samples is None:
        return None
    start = params.offset or 0
    return start, start + params.n_samples


def rounded_streaming_cache_params(params: DataloaderParams) -> DataloaderParams:
    """Expand a bounded streaming selection to rounding-aligned boundaries."""

    selection_range = _selection_range(params)
    if not params.streaming or selection_range is None:
        return params

    requested_start, requested_end = selection_range
    rounding = params.streaming_cache_rounding
    cache_start = (requested_start // rounding) * rounding
    cache_end = ((requested_end + rounding - 1) // rounding) * rounding

    # A selection without an explicit offset is shuffled, so retain ``None``
    # rather than changing its ordering mode to an offset selection.
    cache_offset = None if params.offset is None else cache_start
    return replace(
        params,
        offset=cache_offset,
        n_samples=cache_end - cache_start,
    )


def streaming_cache_path(params: DataloaderParams) -> Path:
    """Return the deterministic cache path for a bounded dataset subset."""

    # Group ranges from the same deterministic ordering. Explicit offsets use
    # source order; selections without an offset use the seeded shuffled order.
    cache_key = json.dumps(
        {
            "version": 3,
            "path": params.path,
            "name": getattr(params, "name", None),
            "split": params.split,
            "streaming": params.streaming,
            "selection": "offset" if params.offset is not None else "shuffle",
            "seed": params.seed if params.offset is None else None,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(cache_key.encode()).hexdigest()[:20]
    selection_range = _selection_range(params)
    range_name = (
        "all"
        if selection_range is None
        else f"{selection_range[0]}-{selection_range[1]}"
    )
    return params.streaming_cache_dir / "dataset_subsets" / digest / range_name


def _cached_range(path: Path) -> tuple[int, int] | None:
    try:
        start_text, end_text = path.name.split("-", maxsplit=1)
        start, end = int(start_text), int(end_text)
    except ValueError:
        return None
    return (start, end) if start <= end else None


def load_streaming_dataset_cache(params: DataloaderParams) -> Dataset | None:
    """Load a cached range containing the requested selection."""

    requested = _selection_range(params)
    cache_path = streaming_cache_path(params)
    if requested is None:
        candidates = [(cache_path, (0, 0))] if cache_path.exists() else []
    elif cache_path.parent.exists():
        requested_start, requested_end = requested
        candidates = [
            (path, cached_range)
            for path in cache_path.parent.iterdir()
            if path.is_dir()
            and (cached_range := _cached_range(path)) is not None
            and cached_range[0] <= requested_start
            and cached_range[1] >= requested_end
        ]
        candidates.sort(key=lambda item: item[1][1] - item[1][0])
    else:
        candidates = []

    for candidate, (cached_start, _) in candidates:
        log.info("loading materialized streaming dataset from %s", candidate)
        cached = load_from_disk(candidate)
        if not isinstance(cached, Dataset):
            raise TypeError(f"expected cached Dataset, got {type(cached).__name__}")
        if requested is None:
            return cached
        relative_start = requested[0] - cached_start
        requested_count = requested[1] - requested[0]
        relative_end = min(relative_start + requested_count, len(cached))
        return cached.select(range(relative_start, relative_end))
    return None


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
