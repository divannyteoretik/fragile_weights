"""Dataset loading and preprocessing for text-to-image adapters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypedDict, cast

import torch
from datasets import Dataset, IterableDataset, load_dataset
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from fragile_weights.common.dataloader_params import TextToImageDataloaderParams
from fragile_weights.common.dataset_util import (
    load_streaming_dataset_cache,
    materialize_streaming_dataset,
    rounded_streaming_cache_params,
    select_samples,
)


class TextToImageInputBatch(TypedDict):
    images: torch.Tensor
    captions: list[str]


ImageTransform = Callable[[Any], torch.Tensor]


def _caption(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            raise ValueError("caption list is empty")
        first = value[0]
        if isinstance(first, str):
            return first
    raise TypeError(f"unsupported caption value: {type(value).__name__}")


def make_text_to_image_collate_fn(
    transform: ImageTransform,
    *,
    image_column: str,
    caption_column: str,
) -> Callable[[Sequence[dict[str, Any]]], TextToImageInputBatch]:
    def collate(rows: Sequence[dict[str, Any]]) -> TextToImageInputBatch:
        images = []
        captions = []
        for row in rows:
            image = row[image_column]
            if isinstance(image, Image.Image):
                image = image.convert("RGB")
            images.append(transform(image))
            captions.append(_caption(row[caption_column]))
        return {"images": torch.stack(images), "captions": captions}

    return collate


def make_text_to_image_dataloader(
    params: TextToImageDataloaderParams,
    transform: ImageTransform,
) -> DataLoader:
    """Load a deterministic, optionally streamed image-caption subset."""
    cached = (
        load_streaming_dataset_cache(params) if params.n_samples is not None else None
    )
    if cached is not None:
        dataset: Dataset | IterableDataset = cached
    else:
        try:
            loaded = load_dataset(
                path=params.path,
                name=params.name,
                split=params.split,
                streaming=params.streaming,
            )
        except RuntimeError as error:
            if "Dataset scripts are no longer supported" not in str(error):
                raise
            raise RuntimeError(
                f"dataset {params.path!r} uses a legacy loading script; "
                "choose a scriptless Parquet dataset, such as "
                "'reach-vb/pokemon-blip-captions'"
            ) from error
        cache_params = rounded_streaming_cache_params(params)
        dataset = select_samples(loaded, cache_params)  # ty: ignore[no-matching-overload]
        if params.n_samples is not None and isinstance(
            dataset, (Dataset, IterableDataset)
        ):
            materialize_streaming_dataset(dataset, cache_params)
            cached = load_streaming_dataset_cache(params)
            if cached is None:
                raise RuntimeError("materialized dataset cache could not be reloaded")
            dataset = cached

    collate = make_text_to_image_collate_fn(
        transform,
        image_column=params.image_column,
        caption_column=params.caption_column,
    )
    torch_dataset = cast(TorchDataset[dict[str, Any]], dataset)
    return DataLoader(torch_dataset, batch_size=params.batch_size, collate_fn=collate)
