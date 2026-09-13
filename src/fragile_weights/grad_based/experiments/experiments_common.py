from typing import Any

COMMON_ADAPTER_CONFIG: dict[str, Any] = {
    "filter": "all",
    "device_map": "auto",
    "streaming": False,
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
    "use_cache": False,
    "calib_max_length": 256,
    "act_max_length": 256,
    "eval_max_length": 256,
    "accuracy_tasks": (),
}

IMAGE_ADAPTER_CONFIG: dict[str, Any] = {
    "streaming": True,
    "dataset": "ILSVRC/imagenet-1k",
    "dataset_split": "validation",
    "image_column": "image",
    "label_column": "label",
}

GRAD_SCORE_FNS = ["neg_grad_x_w", "abs_grad_x_w"]

N_RANDOM_LAUNCHES = 5
