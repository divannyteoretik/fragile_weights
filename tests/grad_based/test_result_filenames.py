from fragile_weights.grad_based.run_simple_fragile_weights import experiment_dict_hash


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
