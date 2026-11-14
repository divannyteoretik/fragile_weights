from fragile_weights.grad_based.dataset_config import materialize_dataset_config
from fragile_weights.grad_based.experiments.experiments_common import (
    get_adapter_configs,
)


def test_llm_config_materializes_role_specific_datasets() -> None:
    config = get_adapter_configs(llm_models=["gpt2"])["llm__gpt2"]

    assert "dataset" not in config
    assert config["datasets"]["calibration"]["path"] == (
        "codeparrot/codeparrot-clean-valid"
    )
    assert config["datasets"]["activations"]["offset"] == 2000
    assert [item["path"] for item in config["datasets"]["evaluation"]] == [
        "codeparrot/codeparrot-clean-valid",
        "karpathy/tiny_shakespeare",
    ]


def test_streaming_is_common_to_custom_datasets() -> None:
    config = materialize_dataset_config(
        {
            "type": "llm",
            "streaming": True,
            "datasets": {
                "calibration": {"path": "example/calibration", "streaming": False},
                "activations": None,
                "evaluation": [
                    {"path": "example/evaluation-1", "streaming": False},
                    {"path": "example/evaluation-2"},
                ],
            },
        }
    )

    assert "streaming" not in config
    assert config["datasets"]["calibration"]["streaming"] is True
    assert config["datasets"]["activations"] is None
    assert all(
        dataset["streaming"] is True for dataset in config["datasets"]["evaluation"]
    )


def test_image_config_materializes_disjoint_dataset_ranges() -> None:
    config = materialize_dataset_config(
        {
            "type": "vit",
            "seed": 0,
            "dataset": "example/images",
            "dataset_name": None,
            "dataset_split": "validation",
            "image_column": "image",
            "label_column": "label",
            "streaming": True,
            "streaming_cache_dir": ".dataset_cache",
            "streaming_cache_rounding": 1000,
            "calib_samples": 8,
            "calib_bs": 1,
            "act_samples": 10,
            "act_bs": 2,
            "eval_samples": 25,
            "eval_bs": 5,
        }
    )

    assert config["datasets"]["calibration"]["offset"] == 0
    assert config["datasets"]["activations"]["offset"] == 8
    assert config["datasets"]["evaluation"]["offset"] == 18
    assert config["datasets"]["evaluation"]["batch_size"] == 5
