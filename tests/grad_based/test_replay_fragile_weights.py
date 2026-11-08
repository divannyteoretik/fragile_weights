from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from fragile_weights.grad_based.base.grad_helpers import (
    MaskArtifact,
    MaskTensorRecord,
    apply_sparse_removals,
)
from fragile_weights.grad_based.base.parameter_filters import get_parameter_infos
from fragile_weights.grad_based.replay_fragile_weights import (
    default_replay_output_path,
    replay_result,
)
from fragile_weights.grad_based.results import FragileWeightsLaunchResult


def randomize_result(adapter, source, **kwargs):
    return replay_result(adapter, source, randomize=True, **kwargs)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("result.json.zst", "result__replay.json.zst"),
        ("result.json", "result__replay.json"),
    ],
)
def test_default_replay_output_path_preserves_compression(source, expected):
    assert default_replay_output_path(Path(source), "replay") == Path(expected)


class ToyAdapter:
    def __init__(self) -> None:
        self.first_layer = nn.Linear(8, 4, bias=False)
        self.second_layer = nn.Linear(4, 2)
        self.full_model = nn.Sequential(self.first_layer, self.second_layer)
        self.target_model: nn.Module = self.full_model
        self.parameter_names: tuple[str, ...] = tuple(
            dict(self.full_model.named_parameters())
        )
        with torch.no_grad():
            for parameter in self.full_model.parameters():
                parameter.fill_(1)

    def collect_grads(self) -> None:
        raise AssertionError("randomization must not collect gradients")

    def collect_topk_act(self) -> None:
        return None

    def evaluate(self) -> dict[str, int]:
        return {"zeros": sum(int((p == 0).sum()) for p in self.full_model.parameters())}


def make_source(model: nn.Module) -> FragileWeightsLaunchResult:
    info = get_parameter_infos(model)["0.weight"]
    return FragileWeightsLaunchResult.model_validate(
        {
            "config": {
                "mode": "mnistmlp",
                "dense_fraction_per_iter": 0,
                "sparse_k_per_iter": 1,
            },
            "history": [
                {
                    "iteration": iteration,
                    "sparse_removed_params": None
                    if iteration == 0
                    else [
                        {
                            "parameter_info": info,
                            "index": [0, iteration - 1],
                            "score": 1.0,
                            "gradient": 1.0,
                            "weight_before": 1.0,
                        }
                    ],
                    "dense_removed_params": None,
                    "act_collector": None,
                    "rm_param_stats": None,
                    "eval_result": {"reference": True},
                }
                for iteration in range(3)
            ],
        }
    )


def test_exact_sparse_replay_uses_recorded_removals():
    adapter = ToyAdapter()
    result = replay_result(adapter, make_source(adapter.target_model), seed=17)

    assert result.config["replay"] == {
        "randomize": False,
        "x_factor": 1,
        "seed": 17,
    }
    assert [step.eval_result for step in result.history] == [
        {"zeros": 0},
        {"zeros": 1},
        {"zeros": 2},
    ]
    assert [
        step.sparse_removed_params[0].index
        for step in result.history[1:]
        if step.sparse_removed_params
    ] == [(0, 0), (0, 1)]


def test_randomization_scales_counts_stays_in_tensor_and_does_not_repeat():
    adapter = ToyAdapter()
    source = make_source(adapter.target_model)
    original = source.model_dump()
    result = randomize_result(adapter, source, x_factor=3, seed=17)
    result = FragileWeightsLaunchResult.model_validate_json(result.model_dump_json())
    assert result.validate_for_replay() == "sparse"
    assert result.config["sparse_k_per_iter"] == 3
    history = result.history
    assert [step.eval_result for step in history] == [
        {"zeros": 0},
        {"zeros": 3},
        {"zeros": 6},
    ]
    first_removals = history[1].sparse_removed_params
    second_removals = history[2].sparse_removed_params
    assert first_removals is not None
    assert second_removals is not None
    first = {item.index for item in first_removals}
    second = {item.index for item in second_removals}
    assert len(first) == len(second) == 3
    assert first.isdisjoint(second)
    assert torch.all(adapter.second_layer.weight == 1)
    assert adapter.second_layer.bias is not None
    assert torch.all(adapter.second_layer.bias == 1)
    assert source.model_dump() == original
    replay = ToyAdapter()
    for step in history[1:]:
        assert step.rm_param_stats is not None
        assert step.rm_param_stats.rm_info["0.weight"].n_removed == 3
        assert step.sparse_removed_params is not None
        for item in step.sparse_removed_params:
            assert item.score is None and item.gradient is None
            assert item.weight_before == 1
        apply_sparse_removals(replay.target_model, step.sparse_removed_params)
    assert torch.equal(replay.first_layer.weight, adapter.first_layer.weight)
    rerandomized = randomize_result(ToyAdapter(), result, seed=18)
    assert rerandomized.validate_for_replay() == "sparse"


def test_randomization_is_seeded():
    first, second = ToyAdapter(), ToyAdapter()
    source = make_source(first.target_model)
    assert randomize_result(first, source, seed=9) == randomize_result(
        second, source, seed=9
    )


def test_randomization_changes_with_seed():
    first, second = ToyAdapter(), ToyAdapter()
    source = make_source(first.target_model)
    seed0 = randomize_result(first, source, seed=0)
    seed1 = randomize_result(second, source, seed=1)
    assert [step.sparse_removed_params for step in seed0.history] != [
        step.sparse_removed_params for step in seed1.history
    ]


@pytest.mark.parametrize("factor", [0, -1])
def test_invalid_factor_is_rejected(factor):
    adapter = ToyAdapter()
    with pytest.raises(ValueError, match="at least 1"):
        randomize_result(adapter, make_source(adapter.target_model), x_factor=factor)


def test_mixed_removal_modes_are_rejected():
    source = make_source(ToyAdapter().target_model)
    source.config["dense_fraction_per_iter"] = 0.1
    with pytest.raises(ValueError, match="mixed sparse and dense"):
        source.validate_for_replay()


def test_missing_removals_are_rejected():
    source = make_source(ToyAdapter().target_model)
    source.history[1].sparse_removed_params = None
    with pytest.raises(ValueError, match="iteration 1"):
        source.validate_for_replay()


def test_insufficient_capacity_is_reported():
    adapter = ToyAdapter()
    with pytest.raises(ValueError, match="eligible weights remain"):
        randomize_result(adapter, make_source(adapter.target_model), x_factor=32)


def make_dense_source(model: nn.Module, tmp_path: Path) -> FragileWeightsLaunchResult:
    source = make_source(model)
    source.config["dense_fraction_per_iter"] = 0.1
    parameter_infos = get_parameter_infos(model)
    source.selected_parameter_names = list(parameter_infos)
    for step in source.history[1:]:
        records = {}
        for name, info in parameter_infos.items():
            mask = np.ones(info.shape, dtype=bool)
            if name == "0.weight":
                mask.reshape(-1)[: step.iteration] = False
            records[name] = MaskTensorRecord(parameter_info=info, mask=mask)
        artifact = MaskArtifact(
            directory=tmp_path / f"mask_{step.iteration}",
            record_dict=records,
        )
        artifact.save()
        step.sparse_removed_params = None
        step.dense_removed_params = MaskArtifact.load(
            tmp_path / f"mask_{step.iteration}"
        )
    return source


def test_exact_dense_replay_uses_recorded_masks(tmp_path):
    adapter = ToyAdapter()
    source = make_dense_source(adapter.target_model, tmp_path)
    result = replay_result(adapter, source)

    assert [step.eval_result for step in result.history] == [
        {"zeros": 0},
        {"zeros": 1},
        {"zeros": 2},
    ]
    assert result.validate_for_replay() == "dense"
    assert (
        result.history[1].dense_removed_params == source.history[1].dense_removed_params
    )


def test_dense_replay_reuses_masks_scales_counts_and_is_seeded(tmp_path):
    first, second = ToyAdapter(), ToyAdapter()
    source = make_dense_source(first.target_model, tmp_path)
    original = source.model_dump()
    result = randomize_result(first, source, x_factor=2, seed=7)
    assert result == randomize_result(second, source, x_factor=2, seed=7)
    result = FragileWeightsLaunchResult.model_validate_json(result.model_dump_json())
    history = result.history
    assert [step.eval_result for step in history] == [
        {"zeros": 0},
        {"zeros": 2},
        {"zeros": 6},
    ]
    assert all(step.sparse_removed_params is None for step in history)
    stats = history[2].rm_param_stats
    assert stats is not None
    assert stats.rm_info["0.weight"].n_removed == 4
    assert torch.equal(first.first_layer.weight, second.first_layer.weight)
    assert torch.all(first.second_layer.weight == 1)
    assert source.model_dump() == original


def test_dense_replay_requires_all_saved_masks_before_mutation(tmp_path):
    adapter = ToyAdapter()
    source = make_dense_source(adapter.target_model, tmp_path)
    artifact = source.history[-1].dense_removed_params
    assert artifact is not None and artifact.directory is not None
    record = artifact.record_dict["0.weight"]
    (Path(artifact.directory) / record.mask_filename).unlink()
    with pytest.raises(FileNotFoundError, match="missing saved dense-mask"):
        randomize_result(adapter, source)
    assert adapter.evaluate()["zeros"] == 0


def test_dense_replay_reports_insufficient_nonzero_capacity(tmp_path):
    adapter = ToyAdapter()
    source = make_dense_source(adapter.target_model, tmp_path)
    with pytest.raises(ValueError, match="nonzero weights remain"):
        randomize_result(adapter, source, x_factor=33)
