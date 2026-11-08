from pathlib import Path

from fragile_weights import PROJECT_DIR
from fragile_weights.grad_based.run_simple_fragile_weights import (
    experiment_dict_hash,
    make_result_config,
)


def test_experiment_hash_ignores_device_map() -> None:
    config = {
        "model": "example/model",
        "device_map": "auto",
        "dtype": "bfloat16",
        "seed": 0,
    }
    cuda_config = {**config, "device_map": "cuda"}

    assert experiment_dict_hash(config) == experiment_dict_hash(cuda_config)


def test_experiment_hash_includes_dtype() -> None:
    config = {
        "model": "example/model",
        "device_map": "auto",
        "dtype": "bfloat16",
        "seed": 0,
    }
    float_config = {**config, "dtype": "float32"}

    assert experiment_dict_hash(config) != experiment_dict_hash(float_config)


def test_result_config_excludes_output_controls_and_relativizes_paths() -> None:
    config = {
        "model": "example/model",
        "streaming_cache_dir": PROJECT_DIR / ".dataset_cache",
        "out_dir": PROJECT_DIR / "results",
        "out_file": Path("run.json"),
        "print_filename_only": False,
    }

    assert make_result_config(config) == {
        "model": "example/model",
        "streaming_cache_dir": ".dataset_cache",
    }
