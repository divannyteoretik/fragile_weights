import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from fragile_weights.grad_based.base.grad_helpers import (
    MaskArtifact,
    MaskTensorRecord,
    apply_global_topk_masks,
    get_global_topk_threshold,
    make_dense_global_topk_mask_generator,
)
from fragile_weights.grad_based.base.parameter_filters import get_parameter_infos


def test_mask_record_uses_parameter_info_and_round_trips(tmp_path):
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    parameter_info = get_parameter_infos(model)["0.weight"]
    mask = np.ones(parameter_info.shape, dtype=bool)
    mask[0, 0] = False
    record = MaskTensorRecord(parameter_info=parameter_info, mask=mask)

    serialized = record.model_dump(mode="json")
    assert set(serialized) == {
        "parameter_info",
        "mask_semantics",
        "mask_filename",
    }
    assert serialized["mask_semantics"] == "keep"
    assert record.parameter_name == "0.weight"
    assert record.shape == (2, 3)
    assert record.numel == 6

    record.save_mask(tmp_path)
    loaded = MaskTensorRecord(parameter_info=parameter_info)

    assert loaded.parameter_info == parameter_info
    assert loaded.mask is None
    assert loaded.compressed_mask is None
    assert np.array_equal(loaded.get_mask(tmp_path), mask)
    removal_info = loaded.apply(model, directory=tmp_path)
    assert removal_info.rm_info["0.weight"].n_removed == 1
    linear = model.get_submodule("0")
    assert isinstance(linear, nn.Linear)
    assert linear.weight[0, 0] == 0


def test_mask_record_applies_to_noncontiguous_parameter():
    model = nn.Module()
    weight = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3).T
    model.register_parameter("weight", nn.Parameter(weight))
    assert not model.weight.is_contiguous()

    parameter_info = get_parameter_infos(model)["weight"]
    mask = np.zeros(parameter_info.shape, dtype=bool)
    mask[0, 1] = True
    record = MaskTensorRecord(
        parameter_info=parameter_info,
        mask_semantics="remove",
        mask=mask,
    )

    removal_info = record.apply(model, chunk_size=1)

    assert removal_info.rm_info["weight"].n_removed == 1
    assert model.weight[0, 1] == 0
    assert int(model.weight.eq(0).sum()) == 1


def test_mask_record_rejects_wrong_number_of_elements():
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    parameter_info = get_parameter_infos(model)["0.weight"]
    record = MaskTensorRecord(
        parameter_info=parameter_info,
        mask=np.ones(parameter_info.numel + 1, dtype=bool),
    )

    with pytest.raises(ValueError, match="has 7 elements; expected 6"):
        record.apply(model)


def test_mask_artifact_json_contains_metadata_references(tmp_path):
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    parameter_info = get_parameter_infos(model)["0.weight"]
    record = MaskTensorRecord(
        parameter_info=parameter_info,
        mask=np.ones(parameter_info.shape, dtype=bool),
    )
    artifact = MaskArtifact(
        directory=tmp_path,
        record_dict={parameter_info.parameter_name: record},
    )
    artifact.save()

    manifest = json.loads((tmp_path / "manifest").read_text())
    assert manifest["format_version"] == 2
    assert manifest["mask_semantics"] == "keep"

    serialized = artifact.model_dump(mode="json")

    serialized_record = serialized["record_dict"][parameter_info.parameter_name]
    assert serialized["directory"] == str(tmp_path)
    assert serialized_record["parameter_info"]["parameter_name"] == "0.weight"
    assert serialized_record["mask_semantics"] == "keep"
    assert serialized_record["mask_filename"] == record.mask_filename
    assert "mask" not in serialized_record
    assert "compressed_mask" not in serialized_record


def test_remove_mask_artifact_round_trips_without_changing_polarity(tmp_path):
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(1)
    parameter_info = get_parameter_infos(model)["0.weight"]
    remove_mask = np.zeros(parameter_info.shape, dtype=bool)
    remove_mask[0, 1] = True
    artifact = MaskArtifact(
        directory=tmp_path,
        record_dict={
            parameter_info.parameter_name: MaskTensorRecord(
                parameter_info=parameter_info,
                mask_semantics="remove",
                mask=remove_mask,
            )
        },
    )
    artifact.save()

    manifest = json.loads((tmp_path / "manifest").read_text())
    assert manifest["format_version"] == 2
    assert manifest["mask_semantics"] == "remove"
    loaded = MaskArtifact.load(tmp_path, keep_in_memory=True)
    assert loaded.record_dict["0.weight"].mask_semantics == "remove"
    assert np.array_equal(loaded.record_dict["0.weight"].get_mask(), remove_mask)

    removal_info = loaded.apply(model)
    assert removal_info.rm_info["0.weight"].n_removed == 1
    assert model[0].weight[0, 1] == 0
    assert int(model[0].weight.eq(0).sum()) == 1


def test_legacy_manifest_without_semantics_loads_as_keep_mask(tmp_path):
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(1)
    parameter_info = get_parameter_infos(model)["0.weight"]
    keep_mask = np.ones(parameter_info.shape, dtype=bool)
    keep_mask[1, 2] = False
    record = MaskTensorRecord(parameter_info=parameter_info, mask=keep_mask)
    record.save_mask(tmp_path)
    (tmp_path / "manifest").write_text(
        json.dumps(
            {
                "record_dict": {
                    parameter_info.parameter_name: record.model_dump(mode="json")
                }
            }
        )
    )

    loaded = MaskArtifact.load(tmp_path)
    assert loaded.record_dict["0.weight"].mask_semantics == "keep"
    removal_info = loaded.apply(model)
    assert removal_info.rm_info["0.weight"].n_removed == 1
    assert model[0].weight[1, 2] == 0
    assert int(model[0].weight.eq(0).sum()) == 1


def test_unsaved_mask_artifact_serializes_metadata():
    artifact = MaskArtifact(directory=None, record_dict={})

    assert artifact.model_dump(mode="json") == {
        "directory": None,
        "record_dict": {},
    }


@pytest.mark.parametrize("k", [1, 3, 5, 8])
def test_global_topk_threshold_with_arithmetic_bins(k):
    model = nn.Sequential(nn.Linear(8, 1, bias=False))
    values = torch.tensor([-4, -2, 1, 2, 2, 4, 6, 8], dtype=torch.float32)
    with torch.no_grad():
        model[0].weight.copy_(values.reshape(1, -1))
    model[0].weight.grad = torch.ones_like(model[0].weight)

    threshold = get_global_topk_threshold(
        model,
        parameter_names=("0.weight",),
        score_fn=lambda _grad, weight: weight,
        k=k,
        chunk_size=3,
        n_bins=4,
    )

    assert threshold == torch.topk(values, k).values[-1].item()


@pytest.mark.parametrize(
    "model_shape, expected_numel", [((2, 2, 2), 10), ((2, 3, 1), 13)]
)
@pytest.mark.parametrize("topk_fraction", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("inverse", [False, True])
def test_dense_global_topk_mask_removes_expected_weights(
    model_shape, expected_numel, topk_fraction, inverse
):
    in_features, hidden_features, out_features = model_shape
    model = nn.Sequential(
        nn.Linear(in_features, hidden_features, bias=True),
        nn.Linear(hidden_features, out_features, bias=out_features == 1),
    )
    parameters = list(model.parameters())
    assert sum(parameter.numel() for parameter in parameters) == expected_numel

    next_value = 1
    with torch.no_grad():
        for parameter in parameters:
            values = torch.arange(
                next_value,
                next_value + parameter.numel(),
                dtype=parameter.dtype,
                device=parameter.device,
            )
            parameter.copy_(values.reshape(parameter.shape))
            parameter.grad = torch.ones_like(parameter)
            next_value += parameter.numel()

    parameter_names = tuple(name for name, _ in model.named_parameters())
    k = round(topk_fraction * expected_numel)
    mask_generator = make_dense_global_topk_mask_generator(
        model,
        parameter_names=parameter_names,
        score_fn=lambda _grad, weight: weight,
        k=k,
        select="remove",
        chunk_size=3,
    )
    result = apply_global_topk_masks(
        model,
        mask_generator,
        inverse=inverse,
        keep_in_memory=True,
        mask_artifact_save_dir=None,
    )

    actual = torch.cat([parameter.detach().reshape(-1) for parameter in parameters])
    original = torch.arange(1, expected_numel + 1, dtype=actual.dtype)
    expected = original.clone()
    if inverse:
        expected[: expected_numel - k] = 0
        expected_removed = expected_numel - k
    else:
        expected[-k:] = 0
        expected_removed = k

    assert torch.equal(actual.cpu(), expected)
    assert (
        sum(info.n_removed for info in result.parameter_removal_info.rm_info.values())
        == expected_removed
    )


def test_inverse_dense_mask_covers_parameters_without_gradients():
    model = nn.Sequential(
        nn.Linear(2, 2, bias=False),
        nn.Linear(2, 2, bias=False),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(1)
    model[0].weight.grad = torch.ones_like(model[0].weight)
    assert model[1].weight.grad is None

    parameter_names = tuple(name for name, _ in model.named_parameters())
    mask_generator = make_dense_global_topk_mask_generator(
        model,
        parameter_names=parameter_names,
        score_fn=lambda grad, weight: grad * weight,
        k=1,
        select="remove",
        chunk_size=2,
    )
    result = apply_global_topk_masks(
        model,
        mask_generator,
        inverse=True,
        keep_in_memory=True,
        mask_artifact_save_dir=None,
    )

    assert set(result.mask_artifact.record_dict) == set(parameter_names)
    assert sum(int(parameter.count_nonzero()) for parameter in model.parameters()) == 1
    assert (
        sum(info.n_removed for info in result.parameter_removal_info.rm_info.values())
        == 7
    )


def test_randomized_apply_removes_exact_count_from_loaded_artifact(tmp_path):
    linear = nn.Linear(5, 2, bias=False)
    model = nn.Sequential(linear)
    with torch.no_grad():
        linear.weight.fill_(1)
        linear.weight.reshape(-1)[0] = 0

    parameter_info = get_parameter_infos(model)["0.weight"]
    keep_mask = np.ones(parameter_info.shape, dtype=bool)
    keep_mask.reshape(-1)[:2] = False
    record = MaskTensorRecord(parameter_info=parameter_info, mask=keep_mask)
    artifact = MaskArtifact(
        directory=tmp_path,
        record_dict={parameter_info.parameter_name: record},
    )
    artifact.save()

    loaded = MaskArtifact.load(tmp_path)
    removal_info = loaded.randomized_apply(model, seed=123)
    assert removal_info.rm_info["0.weight"].n_removed == 2
    assert int(linear.weight.eq(0).sum()) == 3


def test_randomized_apply_seed_is_reproducible(tmp_path):
    source_model = nn.Sequential(nn.Linear(5, 2, bias=False))
    parameter_info = get_parameter_infos(source_model)["0.weight"]
    keep_mask = np.ones(parameter_info.shape, dtype=bool)
    keep_mask.reshape(-1)[:4] = False
    artifact = MaskArtifact(
        directory=tmp_path,
        record_dict={
            parameter_info.parameter_name: MaskTensorRecord(
                parameter_info=parameter_info,
                mask=keep_mask,
            )
        },
    )

    layers = [nn.Linear(5, 2, bias=False) for _ in range(2)]
    for linear in layers:
        with torch.no_grad():
            linear.weight.fill_(1)
        artifact.randomized_apply(nn.Sequential(linear), seed=987)

    assert torch.equal(layers[0].weight, layers[1].weight)


def test_randomized_apply_inverts_after_scaling_base_mask(tmp_path):
    source_model = nn.Sequential(nn.Linear(5, 2, bias=False))
    parameter_info = get_parameter_infos(source_model)["0.weight"]
    keep_mask = np.ones(parameter_info.shape, dtype=bool)
    keep_mask.reshape(-1)[:2] = False
    artifact = MaskArtifact(
        directory=tmp_path,
        record_dict={
            parameter_info.parameter_name: MaskTensorRecord(
                parameter_info=parameter_info,
                mask=keep_mask,
            )
        },
    )

    layers = [nn.Linear(5, 2, bias=False) for _ in range(2)]
    for linear in layers:
        with torch.no_grad():
            linear.weight.fill_(1)
    normal_info = artifact.randomized_apply(
        nn.Sequential(layers[0]), x_factor=2, seed=987
    )
    inverse_info = artifact.randomized_apply(
        nn.Sequential(layers[1]), inverse=True, x_factor=2, seed=987
    )

    normal_zero = layers[0].weight.eq(0)
    inverse_zero = layers[1].weight.eq(0)
    assert torch.equal(normal_zero, ~inverse_zero)
    assert normal_info.rm_info["0.weight"].n_removed == 4
    assert inverse_info.rm_info["0.weight"].n_removed == 6
