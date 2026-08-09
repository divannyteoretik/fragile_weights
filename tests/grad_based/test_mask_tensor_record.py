import numpy as np
import torch.nn as nn

from fragile_weights.grad_based.grad_helpers import MaskTensorRecord
from fragile_weights.grad_based.parameter_filters import get_parameter_infos


def test_mask_record_uses_parameter_info_and_round_trips(tmp_path):
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    parameter_info = get_parameter_infos(model)["0.weight"]
    mask = np.ones(parameter_info.shape, dtype=bool)
    mask[0, 0] = False
    record = MaskTensorRecord(parameter_info=parameter_info, mask=mask)

    serialized = record.to_serializable()
    assert set(serialized) == {"parameter_info", "mask", "convention"}
    assert record.parameter_name == "0.weight"
    assert record.shape == (2, 3)
    assert record.numel == 6

    path = tmp_path / "weight.mask"
    record.save(path)
    loaded = MaskTensorRecord.load(path)

    assert loaded.parameter_info == parameter_info
    assert np.array_equal(loaded.mask, mask)
    assert loaded.apply(model) == 1
    assert model[0].weight[0, 0] == 0
