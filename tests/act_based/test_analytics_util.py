import numpy as np

from fragile_weights.act_based import analytics_util
from fragile_weights.common import util


def test_packed_activation_arrays_are_supported():
    activation_layers = [
        {
            "layers": {
                "mlp": util.pack_array(np.array([1.0, -4.0, 2.0, 3.0]))
            },
            "experts": [],
        }
    ]

    assert analytics_util.get_max_all(activation_layers) == -4.0
    assert np.isfinite(analytics_util.get_avg_block_kurtosis(activation_layers))
