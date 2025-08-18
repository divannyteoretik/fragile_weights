from la_selection_algorithms import get_topk_activations_idxs, get_topk_activations
from w_selection_algorithms import (
    get_topk_influential_weights,
    get_topk_influential_weights_global,
    get_topk_maxinput_weights,
    get_topk_maxinput_weights_global,
    get_zeroing_weights,
    get_massive_weights,
)

ALGORITHM_ZEROING_TOPK_ACTIVATIONS_WEIGHTS = {
    "get_activations_idxs_fn": get_topk_activations_idxs,
    "process_layer_activations_fn": get_topk_activations,
    "get_weights_fn": get_zeroing_weights,
}

ALGORITHM_REMOVE_ROWS = {
    "get_activations_idxs_fn": get_topk_activations_idxs,
    "process_layer_activations_fn": get_topk_activations,
    "get_weights_fn": get_massive_weights,
}

ALGORITHM_TOPK_INFLUENTIAL_WEIGHTS_GLOBAL = {
    "get_activations_idxs_fn": get_topk_activations_idxs,
    "process_layer_activations_fn": get_topk_activations,
    "get_weights_fn": get_topk_influential_weights_global,
}

ALGORITHM_TOPK_INFLUENTIAL_WEIGHTS = {
    "get_activations_idxs_fn": get_topk_activations_idxs,
    "process_layer_activations_fn": get_topk_activations,
    "get_weights_fn": get_topk_influential_weights,
}

ALGORITHM_TOPK_MAXINPUT_WEIGHTS = {
    "get_activations_idxs_fn": get_topk_activations_idxs,
    "process_layer_activations_fn": get_topk_activations,
    "get_weights_fn": get_topk_maxinput_weights,
}

ALGORITHM_TOPK_MAXINPUT_WEIGHTS_GLOBAL = {
    "get_activations_idxs_fn": get_topk_activations_idxs,
    "process_layer_activations_fn": get_topk_activations,
    "get_weights_fn": get_topk_maxinput_weights_global,
}
