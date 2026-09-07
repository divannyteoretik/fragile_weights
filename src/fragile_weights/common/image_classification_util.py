"""Reusable data loading for image-classification datasets."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypedDict, cast

import torch
from datasets import Dataset, IterableDataset, load_dataset
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from fragile_weights.common.dataloader_params import (
    ImageClassificationDataloaderParams,
)
from fragile_weights.common.dataset_util import (
    load_streaming_dataset_cache,
    materialize_streaming_dataset,
    rounded_streaming_cache_params,
    select_samples,
)

ImageTransform = Callable[[Any], torch.Tensor]


class ImageClassificationBatch(TypedDict):
    images: torch.Tensor
    labels: torch.Tensor


def make_image_classification_collate_fn(
    transform: ImageTransform,
    *,
    image_column: str = "image",
    label_column: str = "label",
    device: torch.device | str | None = None,
) -> Callable[[Sequence[dict[str, Any]]], ImageClassificationBatch]:
    """Build a collator shared by loaded datasets and existing dataset splits."""

    def collate(rows: Sequence[dict[str, Any]]) -> ImageClassificationBatch:
        images = torch.stack([transform(row[image_column]) for row in rows])
        labels = torch.tensor(
            [int(row[label_column]) for row in rows], dtype=torch.long
        )
        if device is not None:
            images = images.to(device)
            labels = labels.to(device)
        return {"images": images, "labels": labels}

    return collate


def make_image_classification_dataloader(
    params: ImageClassificationDataloaderParams,
    transform: ImageTransform,
    *,
    device: torch.device | str | None = None,
) -> DataLoader:
    """Load and batch a Hugging Face image-classification dataset.

    ``transform`` owns model-specific resizing, normalization, channel layout,
    and optional flattening. Keeping that outside the loader lets this function
    serve MLPs, convolutional networks, and vision transformers. When
    ``params.streaming`` is true, only records consumed through ``skip`` and
    ``take`` are read instead of materializing the full dataset.
    """

    # Check our deterministic, materialized subset cache before asking the Hub
    # to resolve dataset metadata. This is especially important for experiment
    # controls, which repeatedly construct adapters over the same samples.
    cached = (
        load_streaming_dataset_cache(params) if params.n_samples is not None else None
    )
    if cached is not None:
        dataset: Dataset | IterableDataset = cached
    else:
        loaded = load_dataset(
            path=params.path,
            name=params.name,
            split=params.split,
            streaming=params.streaming,
        )
        cache_params = rounded_streaming_cache_params(params)
        dataset = select_samples(loaded, cache_params)
        if params.n_samples is not None and isinstance(
            dataset, (Dataset, IterableDataset)
        ):
            materialize_streaming_dataset(dataset, cache_params)
            cached = load_streaming_dataset_cache(params)
            if cached is None:
                raise RuntimeError("materialized dataset cache could not be reloaded")
            dataset = cached

    collate = make_image_classification_collate_fn(
        transform,
        image_column=params.image_column,
        label_column=params.label_column,
        device=device,
    )
    torch_dataset = cast(TorchDataset[dict[str, Any]], dataset)
    return DataLoader(torch_dataset, batch_size=params.batch_size, collate_fn=collate)
