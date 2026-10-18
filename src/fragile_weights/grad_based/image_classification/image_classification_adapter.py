"""Adapter for single-label image-classification models."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from fragile_weights.common import util
from fragile_weights.common.dataloader_params import (
    ImageClassificationDataloaderParams,
)
from fragile_weights.common.image_classification_util import (
    ImageClassificationBatch,
    ImageTransform,
    make_image_classification_dataloader,
)
from fragile_weights.common.util import log
from fragile_weights.grad_based.base.model_adapter import BaseModelAdapter
from fragile_weights.grad_based.base.parameter_filters import ParamFilter


@dataclass(frozen=True)
class ImageClassificationAdapterConfig:
    calib_dataloader_params: ImageClassificationDataloaderParams
    act_dataloader_params: ImageClassificationDataloaderParams | None
    eval_dataloader_params: ImageClassificationDataloaderParams | None
    act_topk_k: int | None
    all_grads_on_collection: bool = False

    def __post_init__(self) -> None:
        if self.act_topk_k is None and self.act_dataloader_params is not None:
            raise ValueError("act_topk_k must be set if act collection is enabled")

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> Self:
        values = util.config_to_dict(config)
        path = str(values["dataset"])
        name = values.get("dataset_name")
        split = str(values.get("dataset_split", "validation"))
        image_column = str(values.get("image_column", "image"))
        label_column = str(values.get("label_column", "label"))
        seed = int(values.get("seed", 0))
        streaming = bool(values.get("streaming", False))
        streaming_cache_dir = Path(values.get("streaming_cache_dir", ".dataset_cache"))
        streaming_cache_rounding = int(values.get("streaming_cache_rounding", 1000))

        def params(
            *, offset: int, n_samples: int, batch_size: int
        ) -> ImageClassificationDataloaderParams:
            return ImageClassificationDataloaderParams(
                path=path,
                name=name,
                split=split,
                image_column=image_column,
                label_column=label_column,
                offset=offset,
                n_samples=n_samples,
                batch_size=batch_size,
                seed=seed,
                streaming=streaming,
                streaming_cache_dir=streaming_cache_dir,
                streaming_cache_rounding=streaming_cache_rounding,
            )

        calib_samples = int(values["calib_samples"])
        if calib_samples <= 0:
            raise ValueError("calib_samples must be positive")
        calib_params = params(
            offset=0,
            n_samples=calib_samples,
            batch_size=int(values["calib_bs"]),
        )

        act_samples = int(values["act_samples"])
        act_params = None
        if act_samples > 0:
            act_params = params(
                offset=calib_samples,
                n_samples=act_samples,
                batch_size=int(values["act_bs"]),
            )

        eval_samples = int(values["eval_samples"])
        eval_params = None
        if eval_samples > 0:
            eval_params = params(
                offset=calib_samples + act_samples,
                n_samples=eval_samples,
                batch_size=int(values["eval_bs"]),
            )

        result = cls(
            calib_dataloader_params=calib_params,
            act_dataloader_params=act_params,
            eval_dataloader_params=eval_params,
            act_topk_k=values["act_topk_k"],
            all_grads_on_collection=bool(values.get("all_grads_on_collection", False)),
        )
        log.info("ImageClassificationAdapterConfig: %s", result)
        return result


def image_classification_dim_reduction(
    model_name: str, module_name: str, activations: torch.Tensor
) -> torch.Tensor:
    """Retain feature/channel coordinates and reduce sample/spatial axes."""

    del model_name
    if activations.ndim == 2:  # [batch, feature]
        reduction_dims = (0,)
    elif activations.ndim == 3:  # [batch, patch, feature]
        reduction_dims = (0, 1)
    elif activations.ndim == 4:  # [batch, channel, height, width]
        reduction_dims = (0, 2, 3)
    else:
        raise ValueError(
            f"unsupported activation shape for {module_name}: "
            f"{tuple(activations.shape)}"
        )
    return activations.abs().amax(dim=reduction_dims)


def image_classification_logits(
    model: nn.Module, batch: ImageClassificationBatch
) -> torch.Tensor:
    output = image_classification_forward(model, batch)
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, Mapping):
        logits = output.get("logits")
    else:
        logits = getattr(output, "logits", None)
    if not isinstance(logits, torch.Tensor):
        raise TypeError(
            f"classification model returned unsupported output {type(output).__name__}"
        )
    return logits


def image_classification_loss(
    model: nn.Module, batch: ImageClassificationBatch
) -> torch.Tensor:
    logits = image_classification_logits(model, batch)
    labels = batch["labels"].to(device=logits.device)
    return nn.functional.cross_entropy(logits, labels, reduction="sum")


def image_classification_forward(
    model: nn.Module, batch: ImageClassificationBatch
) -> Any:
    parameter = next(model.parameters())
    images = batch["images"].to(device=parameter.device, dtype=parameter.dtype)
    return model(images)


def log_image_classification_label_coverage(
    dataloader: Iterable[ImageClassificationBatch], subset_name: str
) -> int:
    """Log and return the number of unique labels in a selected subset."""
    labels: set[int] = set()
    n_samples = 0
    for batch in dataloader:
        batch_labels = batch["labels"].detach().cpu().reshape(-1)
        labels.update(int(label) for label in batch_labels.tolist())
        n_samples += batch_labels.numel()
    log.info(
        "%s label coverage: %d unique labels across %d samples",
        subset_name,
        len(labels),
        n_samples,
    )
    return len(labels)


def evaluate_image_classification(
    model: nn.Module, dataloader: Iterable[ImageClassificationBatch]
) -> dict[str, float | int]:
    """Evaluate a classifier while preserving its train/eval mode."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    try:
        with torch.inference_mode():
            for batch in dataloader:
                logits = image_classification_logits(model, batch)
                labels = batch["labels"].to(device=logits.device)
                total_loss += float(
                    nn.functional.cross_entropy(logits, labels, reduction="sum")
                )
                total_correct += int((logits.argmax(dim=-1) == labels).sum())
                total_samples += labels.numel()
    finally:
        model.train(was_training)

    if total_samples == 0:
        raise ValueError("evaluation dataloader is empty")
    return {
        "accuracy": total_correct / total_samples,
        "cross_entropy": total_loss / total_samples,
        "n_samples": total_samples,
    }


def _convert_pil_image_to_rgb(image: Any) -> Any:
    """Convert non-RGB PIL inputs while leaving other processor inputs intact."""
    if isinstance(image, Image.Image) and image.mode != "RGB":
        return image.convert("RGB")
    return image


class ImageClassificationModelAdapter(BaseModelAdapter):
    """Adapter shared by MLP, convolutional, and transformer classifiers."""

    expected_model_types: frozenset[str] = frozenset()
    config: ImageClassificationAdapterConfig | None = None

    def __init__(
        self,
        model: nn.Module,
        param_filter: ParamFilter,
        *,
        grad_dataloader: Iterable[ImageClassificationBatch],
        act_dataloader: Iterable[ImageClassificationBatch] | None = None,
        eval_dataloader: Iterable[ImageClassificationBatch] | None = None,
        act_topk_k: int | None = 10,
        all_grads_on_collection: bool = False,
    ) -> None:
        self.eval_dataloader = eval_dataloader
        super().__init__(
            full_model=model,
            target_model=model,
            param_filter=param_filter,
            grad_dataloader=grad_dataloader,
            grad_loss_fn=image_classification_loss,
            act_dataloader=act_dataloader,
            act_topk_k=act_topk_k,
            act_dim_reduction_fn=image_classification_dim_reduction,
            act_forward_fn=image_classification_forward,
            all_grads_on_collection=all_grads_on_collection,
        )

    @classmethod
    def from_model_and_transform(
        cls,
        model: nn.Module,
        param_filter: ParamFilter,
        config: ImageClassificationAdapterConfig,
        transform: ImageTransform,
    ) -> Self:
        grad_dataloader = make_image_classification_dataloader(
            config.calib_dataloader_params, transform
        )
        act_dataloader = (
            make_image_classification_dataloader(
                config.act_dataloader_params, transform
            )
            if config.act_dataloader_params is not None
            else None
        )
        eval_dataloader = (
            make_image_classification_dataloader(
                config.eval_dataloader_params, transform
            )
            if config.eval_dataloader_params is not None
            else None
        )
        log_image_classification_label_coverage(grad_dataloader, "calib")
        if eval_dataloader is not None:
            log_image_classification_label_coverage(eval_dataloader, "eval")
        adapter = cls(
            model,
            param_filter,
            grad_dataloader=grad_dataloader,
            act_dataloader=act_dataloader,
            eval_dataloader=eval_dataloader,
            act_topk_k=config.act_topk_k,
            all_grads_on_collection=config.all_grads_on_collection,
        )
        adapter.config = config
        return adapter

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> Self:
        values = util.config_to_dict(config)
        model_name = str(values["model"])
        model = AutoModelForImageClassification.from_pretrained(
            model_name,
            dtype=util.torch_dtype(values.get("dtype", "float32")),
            device_map=values.get("device_map", "auto"),
        )
        model.eval()

        model_type = str(getattr(model.config, "model_type", ""))
        if cls.expected_model_types and model_type not in cls.expected_model_types:
            expected = ", ".join(sorted(cls.expected_model_types))
            raise ValueError(
                f"{cls.__name__} expected model type in [{expected}], "
                f"got {model_type!r}"
            )

        processor = AutoImageProcessor.from_pretrained(model_name)

        def transform(image: Any) -> torch.Tensor:
            # ImageNet contains a small number of grayscale images. Recent fast
            # image processors preserve their single channel, then fail when
            # applying the model's three-channel normalization statistics.
            image = _convert_pil_image_to_rgb(image)
            processed = processor(images=image, return_tensors="pt")
            return processed["pixel_values"][0]

        return cls.from_model_and_transform(
            model,
            ParamFilter.from_config(values),
            ImageClassificationAdapterConfig.from_config(values),
            transform,
        )

    def evaluate(self) -> dict[str, Any] | None:
        if self.eval_dataloader is None:
            return None
        return evaluate_image_classification(self.full_model, self.eval_dataloader)
