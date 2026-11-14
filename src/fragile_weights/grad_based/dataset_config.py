"""Materialize role-specific dataset configs before hashing or adapter loading."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from fragile_weights.common.dataloader_params import (
    ImageClassificationDataloaderParams,
    TextToImageDataloaderParams,
)
from fragile_weights.config.dataset_configs import (
    ACT_CODEPARROT_PARAMS,
    CALIB_CODEPARROT_PARAMS,
    LLM_EVAL_PPL_TASKS,
)

_FLAT_DATASET_KEYS = {
    "act_bs",
    "act_max_length",
    "act_samples",
    "calib_bs",
    "calib_max_length",
    "calib_samples",
    "caption_column",
    "dataset",
    "dataset_name",
    "dataset_split",
    "eval_bs",
    "eval_max_length",
    "eval_samples",
    "image_column",
    "label_column",
    "streaming",
    "streaming_cache_dir",
    "streaming_cache_rounding",
}


def _shared(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": int(config["seed"]),
        "streaming": bool(config["streaming"]),
        "streaming_cache_dir": config["streaming_cache_dir"],
        "streaming_cache_rounding": int(config["streaming_cache_rounding"]),
    }


def _llm_datasets(config: dict[str, Any]) -> dict[str, Any]:
    shared = _shared(config)
    calibration = replace(
        CALIB_CODEPARROT_PARAMS,
        n_samples=int(config["calib_samples"]),
        batch_size=int(config["calib_bs"]),
        max_length=int(config["calib_max_length"]),
        **shared,
    )
    activation = None
    if int(config["act_samples"]) > 0:
        activation = replace(
            ACT_CODEPARROT_PARAMS,
            n_samples=int(config["act_samples"]),
            batch_size=int(config["act_bs"]),
            max_length=int(config["act_max_length"]),
            **shared,
        )
    evaluation: list[dict[str, Any]] = []
    if int(config["eval_samples"]) > 0:
        evaluation = [
            asdict(
                replace(
                    params,
                    n_samples=int(config["eval_samples"]),
                    batch_size=int(config["eval_bs"]),
                    max_length=int(config["eval_max_length"]),
                    **shared,
                )
            )
            for params in LLM_EVAL_PPL_TASKS
        ]
    return {
        "calibration": asdict(calibration),
        "activations": None if activation is None else asdict(activation),
        "evaluation": evaluation,
    }


def _image_datasets(config: dict[str, Any], *, text_to_image: bool) -> dict[str, Any]:
    params_type = (
        TextToImageDataloaderParams
        if text_to_image
        else ImageClassificationDataloaderParams
    )
    common: dict[str, Any] = {
        "path": str(config["dataset"]),
        "name": config["dataset_name"],
        "split": str(config["dataset_split"]),
        **_shared(config),
    }
    if text_to_image:
        common.update(
            image_column=str(config["image_column"]),
            caption_column=str(config["caption_column"]),
        )
    else:
        common.update(
            image_column=str(config["image_column"]),
            label_column=str(config["label_column"]),
        )

    calibration_count = int(config["calib_samples"])
    activation_count = int(config["act_samples"])

    def make(offset: int, count: int, batch_size: int) -> dict[str, Any] | None:
        if count <= 0:
            return None
        return asdict(
            params_type(
                **common,
                offset=offset,
                n_samples=count,
                batch_size=batch_size,
            )
        )

    return {
        "calibration": make(0, calibration_count, int(config["calib_bs"])),
        "activations": make(calibration_count, activation_count, int(config["act_bs"])),
        "evaluation": make(
            calibration_count + activation_count,
            int(config["eval_samples"]),
            int(config["eval_bs"]),
        ),
    }


def _with_streaming(dataset: Any, streaming: bool) -> Any:
    if dataset is None:
        return None
    if isinstance(dataset, list):
        return [{**item, "streaming": streaming} for item in dataset]
    return {**dataset, "streaming": streaming}


def materialize_dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    """Replace flat dataset options with the exact role-specific datasets used."""
    if "datasets" in config:
        result = {
            key: value for key, value in config.items() if key not in _FLAT_DATASET_KEYS
        }
        result["datasets"] = {
            role: _with_streaming(dataset, bool(config["streaming"]))
            for role, dataset in config["datasets"].items()
        }
        return result
    adapter_type = str(config.get("type") or config.get("mode"))
    if adapter_type == "llm":
        datasets = _llm_datasets(config)
    elif adapter_type in {"mnistmlp", "resnet", "vit"}:
        datasets = _image_datasets(config, text_to_image=False)
    elif adapter_type == "stable-diffusion":
        datasets = _image_datasets(config, text_to_image=True)
    else:
        raise ValueError(f"unsupported adapter type: {adapter_type!r}")
    result = {
        key: value for key, value in config.items() if key not in _FLAT_DATASET_KEYS
    }
    result["datasets"] = datasets
    return result
