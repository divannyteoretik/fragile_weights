"""MNIST MLP integration for the gradient-based fragile-weight experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from fragile_weights.common import util
from fragile_weights.config.dataset_configs import MNISTMLP_CALIB_PARAMS
from fragile_weights.grad_based.base.parameter_filters import ParamFilter

from .image_classification_adapter import (
    ImageClassificationAdapterConfig,
    ImageClassificationModelAdapter,
)
from .mnistmlp_model import load_from_checkpoint
from .mnistmlp_model import mnist_mlp_transform as mnist_mlp_transform


@dataclass(frozen=True)
class MNISTMLPModelAdapterConfig(ImageClassificationAdapterConfig):
    all_grads_on_collection: bool = True

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> Self:
        return super().from_config(
            {
                "dataset": MNISTMLP_CALIB_PARAMS.path,
                "dataset_split": MNISTMLP_CALIB_PARAMS.split,
                "all_grads_on_collection": True,
                **util.config_to_dict(config),
            }
        )


class MNISTMLPModelAdapter(ImageClassificationModelAdapter):
    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "MNISTMLPModelAdapter":
        values = util.config_to_dict(config)
        model = load_from_checkpoint(
            Path(values["model"]),
            hidden_size=int(values.get("hidden_size", 256)),
            negative_slope=float(values.get("negative_slope", 0.0)),
            device_map=values.get("device_map", "auto"),
            dtype=util.torch_dtype(values.get("dtype", "float32")),
        )
        return cls.from_model_and_transform(
            model,
            ParamFilter.from_config(values),
            MNISTMLPModelAdapterConfig.from_config(values),
            mnist_mlp_transform,
        )
