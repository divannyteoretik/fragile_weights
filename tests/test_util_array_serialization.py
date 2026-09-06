import math

import numpy as np
import pytest
import torch

from fragile_weights.common import util


@pytest.mark.parametrize("shape", [(17,), (3, 5), (2, 3, 7), (0,)])
def test_boolean_array_round_trip_uses_bitpacked_storage(shape):
    rng = np.random.default_rng(0)
    array = rng.integers(0, 2, size=shape, dtype=np.uint8).view(np.bool_)

    packed = util.pack_array(array)

    assert packed["bitpacked"] is True
    assert len(packed["data"]) == math.ceil(array.size / 8)
    assert np.array_equal(util.unpack_array(packed), array)
    assert np.array_equal(
        util.unpack_array_compressed(util.pack_array_compressed(array)), array
    )


def test_old_byte_per_boolean_record_remains_readable():
    array = np.array([[True, False, True], [False, False, True]])
    old_record = {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "data": array.tobytes(),
    }

    restored = util.unpack_array(old_record)

    assert restored.dtype == np.bool_
    assert np.array_equal(restored, array)


def test_non_boolean_array_storage_is_unchanged():
    array = np.arange(12, dtype=np.float32).reshape(3, 4)

    packed = util.pack_array(array)

    assert "bitpacked" not in packed
    assert packed["data"] == array.tobytes()
    assert np.array_equal(util.unpack_array(packed), array)


def test_bfloat16_tensor_uses_16_bit_storage_and_unpacks_as_float32():
    tensor = torch.tensor(
        [[-3.5, 0.0, 1.25], [float("inf"), float("-inf"), float("nan")]],
        dtype=torch.bfloat16,
    )

    packed = util.pack_tensor(tensor)
    restored = util.unpack_array(packed)

    assert packed["dtype"] == "bfloat16"
    assert packed["storage_dtype"] == "<u2"
    assert len(packed["data"]) == tensor.numel() * 2
    assert restored.dtype == np.float32
    assert np.array_equal(
        restored,
        tensor.float().numpy(),
        equal_nan=True,
    )


def test_float16_tensor_remains_float16_unless_cast_is_requested():
    tensor = torch.tensor([1.25, -2.5, 3.0], dtype=torch.float16)
    packed = util.pack_tensor(tensor)

    restored = util.unpack_array(packed)
    restored_fp32 = util.unpack_array(packed, as_dtype=np.dtype(np.float32))

    assert restored.dtype == np.float16
    assert len(packed["data"]) == tensor.numel() * 2
    assert np.array_equal(restored, tensor.numpy())
    assert restored_fp32.dtype == np.float32
    assert np.array_equal(restored_fp32, tensor.float().numpy())
