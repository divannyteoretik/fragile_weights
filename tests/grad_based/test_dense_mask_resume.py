import json

import pytest

from fragile_weights.grad_based.results import FragileWeightsLaunchResult


def write_result(path, iteration, artifact=None):
    path.write_text(
        json.dumps(
            {
                "config": {"dense_fraction_per_iter": 0.1},
                "history": [
                    {
                        "iteration": i,
                        "sparse_removed_params": None,
                        "dense_removed_params": artifact if i > 0 else None,
                        "act_collector": None,
                        "rm_param_stats": None,
                        "eval_result": None,
                    }
                    for i in range(iteration + 1)
                ],
            }
        )
    )


@pytest.mark.parametrize("iteration", [0, 1])
def test_result_without_saved_mask_is_incomplete(tmp_path, iteration):
    path = tmp_path / "result.json"
    write_result(path, iteration)
    assert FragileWeightsLaunchResult.load_completed(path, iterations=1) is None


def test_missing_or_truncated_result_is_incomplete(tmp_path):
    path = tmp_path / "result.json"
    assert FragileWeightsLaunchResult.load_completed(path, iterations=1) is None
    path.write_text('{"config":')
    assert FragileWeightsLaunchResult.load_completed(path, iterations=1) is None


def test_completed_result_requires_final_iteration_and_saved_artifact(tmp_path):
    path = tmp_path / "result.json"
    artifact_dir = tmp_path / "mask"
    artifact_dir.mkdir()
    write_result(path, 1, {"directory": str(artifact_dir), "record_dict": {}})
    assert FragileWeightsLaunchResult.load_completed(path, iterations=1) is None
    (artifact_dir / "manifest").write_text("{}")
    result = FragileWeightsLaunchResult.load_completed(path, iterations=1)
    assert result is not None
    assert result.validate_for_replay() == "dense"
    assert FragileWeightsLaunchResult.load_completed(path, iterations=2) is None


@pytest.mark.parametrize("explicit_iterations", [None, 1])
def test_replay_accepts_partial_history_but_completion_requires_all_iterations(
    tmp_path, caplog, explicit_iterations
):
    path = tmp_path / "result.json"
    write_result(path, 0)
    result = FragileWeightsLaunchResult.model_validate_json(path.read_text())
    result.config["iterations"] = 1
    assert result.validate_for_replay(iterations=explicit_iterations) == "dense"
    assert "replaying available history only" in caplog.text
    assert "0 saved iterations (expected 1)" in caplog.text
    assert FragileWeightsLaunchResult.load_completed(path, iterations=1) is None


@pytest.mark.parametrize("indices", [[], [1], [0, 2], [0, 0]])
def test_replay_rejects_missing_baseline_or_unordered_history(tmp_path, indices):
    path = tmp_path / "result.json"
    write_result(path, 1)
    result = FragileWeightsLaunchResult.model_validate_json(path.read_text())
    baseline = result.history[0]
    result.history = [baseline.model_copy(update={"iteration": i}) for i in indices]
    with pytest.raises(ValueError, match="contiguous"):
        result.validate_for_replay()
