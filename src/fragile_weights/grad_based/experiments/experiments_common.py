from collections.abc import Iterable, Mapping
from typing import Any

from fragile_weights.grad_based.dataset_config import materialize_dataset_config

COMMON_ADAPTER_CONFIG: dict[str, Any] = {
    "filter": "all",
    "seed": 0,
    "device_map": "auto",
    "streaming": False,
    "streaming_cache_dir": ".dataset_cache",
    "streaming_cache_rounding": 1000,
    "calib_samples": 8,
    "calib_bs": 1,
    "act_samples": 10,
    "act_bs": 1,
    "act_topk_k": 10,
    "eval_samples": 25,
    "eval_bs": 1,
    "all_grads_on_collection": False,
}

LLM_ADAPTER_CONFIG: dict[str, Any] = {
    "dtype": "bfloat16",
    "use_cache": False,
    "attn_implementation": None,
    "calib_max_length": 256,
    "act_max_length": 256,
    "eval_max_length": 256,
    "accuracy_tasks": (),
}

IMAGE_ADAPTER_CONFIG: dict[str, Any] = {
    "dtype": "float32",
    "streaming": True,
    "dataset": "ILSVRC/imagenet-1k",
    "dataset_name": None,
    "dataset_split": "validation",
    "image_column": "image",
    "label_column": "label",
}


def get_adapter_configs(
    *,
    llm_models: Iterable[str] = (),
    vit_models: Iterable[str] = (),
    resnet_models: Iterable[str] = (),
    llm_overrides: Mapping[str, Any] | None = None,
    image_overrides: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build named adapter configs for a language-and-vision model grid.

    Configs are assembled when this function is called, so command-line
    overrides made to ``COMMON_ADAPTER_CONFIG`` are included in every entry.
    """
    llm_config = {
        **COMMON_ADAPTER_CONFIG,
        **LLM_ADAPTER_CONFIG,
        **(llm_overrides or {}),
    }
    image_config = {
        **COMMON_ADAPTER_CONFIG,
        **IMAGE_ADAPTER_CONFIG,
        **(image_overrides or {}),
    }
    configs = {
        **{
            f"llm__{model_path}": {
                **llm_config,
                "type": "llm",
                "model": model_path,
            }
            for model_path in llm_models
        },
        **{
            f"vit__{model_path}": {
                **image_config,
                "type": "vit",
                "model": model_path,
            }
            for model_path in vit_models
        },
        **{
            f"resnet__{model_path}": {
                **image_config,
                "type": "resnet",
                "model": model_path,
            }
            for model_path in resnet_models
        },
    }
    return {
        name: materialize_dataset_config(config) for name, config in configs.items()
    }


GRAD_SCORE_FNS = ["neg_grad_x_w", "abs_grad_x_w"]

N_RANDOM_LAUNCHES = 5
