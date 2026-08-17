import math

import numpy as np
import pytest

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
