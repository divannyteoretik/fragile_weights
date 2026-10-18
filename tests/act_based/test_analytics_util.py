import numpy as np
import pandas as pd
import pytest

from fragile_weights.act_based import analytics_util
from fragile_weights.common import util


def test_packed_activation_arrays_are_supported():
    activation_layers = [
        {
            "layers": {"mlp": util.pack_array(np.array([1.0, -4.0, 2.0, 3.0]))},
            "experts": [],
        }
    ]

    assert analytics_util.get_max_all(activation_layers) == -4.0
    assert np.isfinite(analytics_util.get_avg_block_kurtosis(activation_layers))


def test_smape_compares_pandas_series_positionally():
    first = pd.Series([1.0, 2.0], index=[0, 1])
    second = pd.Series([1.0, 4.0], index=[2, 3])

    assert analytics_util.smape(first, second) == pytest.approx(1 / 3)


def test_smape_treats_two_zero_values_as_zero_error():
    assert analytics_util.smape([0.0, 1.0], [0.0, 0.0]) == pytest.approx(1.0)


def test_smape_rejects_different_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        analytics_util.smape([1.0], [1.0, 2.0])
