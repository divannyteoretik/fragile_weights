from pathlib import Path

from fragile_weights import PROJECT_DIR
from fragile_weights.grad_based.run_simple_fragile_weights import (
    experiment_dict_hash,
    make_result_config,
)


def test_experiment_hash_ignores_operational_fields() -> None:
    config = {
        "model": "example/model",
        "dtype": "bfloat16",
        "datasets": {"calibration": {"path": "example/dataset"}},
    }
    operational_config = {
        **config,
        "device_map": "cuda",
        "out_dir": Path("other-results"),
        "out_file": Path("custom.json.zst"),
        "print_filename_only": True,
        "seed": 123,
        "streaming_cache_dir": Path("other-cache"),
        "streaming_cache_rounding": 2000,
        "datasets": {
            "calibration": {
                "path": "example/dataset",
                "streaming_cache_dir": Path("nested-cache"),
                "streaming_cache_rounding": 4000,
                "seed": 123,
            }
        },
    }

    assert experiment_dict_hash(config) == experiment_dict_hash(operational_config)


def test_experiment_hash_normalizes_project_paths() -> None:
    relative_model = Path("results/checkpoints/model.pt")
    absolute_config = {"model": PROJECT_DIR / relative_model}
    relative_config = {"model": relative_model.as_posix()}

    assert experiment_dict_hash(absolute_config) == experiment_dict_hash(
        relative_config
    )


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
