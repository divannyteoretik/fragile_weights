"""MNIST MLP integration for the gradient-based fragile-weight experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fragile_weights.common import util
from fragile_weights.grad_based.base.parameter_filters import ParamFilter

from .image_classification_adapter import (
    ImageClassificationAdapterConfig,
    ImageClassificationModelAdapter,
)
from .mnistmlp_model import load_from_checkpoint
from .mnistmlp_model import mnist_mlp_transform as mnist_mlp_transform


@dataclass(frozen=True)
class MNISTMLPModelAdapterConfig(ImageClassificationAdapterConfig):
    pass


class MNISTMLPModelAdapter(ImageClassificationModelAdapter):
    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "MNISTMLPModelAdapter":
        values = util.config_to_dict(config)
        model = load_from_checkpoint(
            Path(values["model"]),
            hidden_size=int(values["hidden_size"]),
            negative_slope=float(values["negative_slope"]),
            device_map=values["device_map"],
            dtype=util.torch_dtype(values["dtype"]),
        )
        return cls.from_model_and_transform(
            model,
            ParamFilter.from_config(values),
            MNISTMLPModelAdapterConfig.from_config(values),
            mnist_mlp_transform,
        )
