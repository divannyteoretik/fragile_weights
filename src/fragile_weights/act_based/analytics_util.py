import numpy as np
from scipy.stats import kurtosis, pearsonr

from fragile_weights.common import util


def get_correlation(arr1, arr2):
    return pearsonr(arr1, arr2)[0]


def _as_array(value):
    """Normalize legacy lists and current packed-array records to NumPy."""
    if isinstance(value, dict) and {"shape", "dtype", "data"} <= value.keys():
        return util.unpack_array(value)
    return np.asarray(value)


def get_maxabs_with_sign(arr):
    arr = _as_array(arr)
    argmax_idx = util.argmax_multidim(arr)
    return arr[argmax_idx]


# a function where we iterate on all layers in blocks
# just a check that we don't miss anything when we iterate only on LALayerType
def get_max_per_block_all_manual(activation_layers):
    def get_layers_max(block_layers):
        cur_max = 0
        for layer_type_or_name, layer_data in block_layers.items():
            layer_data = _as_array(layer_data)
            l_argmax = get_maxabs_with_sign(layer_data)
            if np.abs(l_argmax) > np.abs(cur_max):
                cur_max = l_argmax
        return cur_max

    n_blocks = len(activation_layers)
    block_max_arr = np.zeros((n_blocks,))
    for block_idx, block in enumerate(activation_layers):
        block_layers = block["layers"]
        cur_max = get_layers_max(block_layers)
        for expert_block in block["experts"]:
            expert_max = get_layers_max(block_layers)
            if np.abs(expert_max) > np.abs(cur_max):
                cur_max = expert_max
        block_max_arr[block_idx] = cur_max
    return block_max_arr


def per_block_mapreduce(
    activation_layers, map_fn=get_maxabs_with_sign, reduce_fn=get_maxabs_with_sign
):
    n_blocks = len(activation_layers)
    block_results_arr = np.zeros((n_blocks,))

    def apply_map_fn(arr):
        return map_fn(_as_array(arr).flatten())

    for block_idx, block in enumerate(activation_layers):
        block_layers = block["layers"]
        layers_map_res = [*map(apply_map_fn, block_layers.values())]

        expert_map_res = []
        for expert_block in block["experts"]:
            cur_res = [*map(apply_map_fn, expert_block.values())]
            expert_map_res.extend(cur_res)

        all_block_res = layers_map_res + expert_map_res
        block_results_arr[block_idx] = reduce_fn(all_block_res)
    return block_results_arr


def get_max_per_block_all(activation_layers):
    return per_block_mapreduce(
        activation_layers, map_fn=get_maxabs_with_sign, reduce_fn=get_maxabs_with_sign
    )


def get_avg_kurt_per_block(activation_layers):
    return per_block_mapreduce(activation_layers, map_fn=kurtosis, reduce_fn=np.mean)


def get_max_all(activation_layers):
    max_per_block = get_max_per_block_all(activation_layers)
    return get_maxabs_with_sign(max_per_block)


def get_absmax_per_block_all(activation_layers):
    return np.abs(get_max_per_block_all(activation_layers))


def get_absmax_all(activation_layers):
    return np.abs(get_max_all(activation_layers))


def get_avg_block_kurtosis(activation_layers):
    return np.mean(get_avg_kurt_per_block(activation_layers))


def get_experiment_params(experiment_data):
    named_params = experiment_data["info"]["experiment_params_names"]
    params = experiment_data["info"]["experiment_params"]
    # algorithm_params = params["algorithm_params"]
    # for now, we work only with algorithms that select top-K large activations,
    # and that have the same topk in get_activations_idxs_fn and in
    # process_layer_activations_fn
    # TODO: handle params in threshold-based activation selection
    la_selection_params = params["get_activations_fn_params"]
    if "n_topk" in la_selection_params:
        named_params["la_per_iter"] = la_selection_params["n_topk"]
    if "maxtoken_only" in la_selection_params:
        named_params["maxtoken_only"] = la_selection_params["maxtoken_only"]
    w_selection_params = params["get_weights_fn_params"]
    if "n_topk_weights" in w_selection_params:
        named_params["w_per_iter"] = w_selection_params["n_topk_weights"]
    if "get_biases" in w_selection_params:
        named_params["handle_biases"] = w_selection_params["get_biases"]
    return named_params


def get_eval_results(iinfo):
    res_acc = {}
    acc_results = iinfo["eval_results"]["acc"]["results"]
    for task_name, task_result in acc_results.items():
        res_acc[f"acc_{task_name}"] = task_result["acc,none"]
    # print(res_acc)
    avg_acc = float(np.mean(list(res_acc.values())))

    ppl_results = iinfo["eval_results"]["ppl"]

    res_ppl = {}
    for ds_name, ppl_val in ppl_results.items():
        ds_name_short = ds_name.split("/")[0]
        res_ppl[f"ppl_{ds_name_short}"] = ppl_val
    avg_ppl = float(np.mean(list(res_ppl.values())))

    res = {**res_acc, **res_ppl, "avg_ppl": avg_ppl, "avg_acc": avg_acc}
    return res


def get_experiment_stats(experiment_data):
    res = []
    # params = experiment_data["info"]["experiment_params_names"]
    named_params = get_experiment_params(experiment_data)
    total_n_weights_removed = 0
    modified_activations = set()
    for i, iinfo in enumerate(experiment_data["inference_infos"]):
        eval_results = get_eval_results(iinfo)
        la_layers = iinfo["activation_info"]["activation_layers"]
        avg_kurtosis = get_avg_block_kurtosis(la_layers)
        max_la_value = get_max_all(la_layers)
        absmax_la_value = abs(max_la_value)
        n_weights_removed = len(iinfo["weights_removed"])
        total_n_weights_removed += n_weights_removed
        # print("modified_activations:", iinfo["modified_activations"])

        # there are no modified la on the first iter
        # and iinfo["modified_activations"]==None in this case
        cur_modified_activations = set()
        if iinfo["modified_activations"]:
            cur_modified_activations = iinfo["modified_activations"]
            cur_modified_activations = set(
                util.lists_to_tuples(cur_modified_activations)
            )
        modified_activations = modified_activations.intersection(
            cur_modified_activations
        )

        _all_la_on_first_token = None
        la_arr = iinfo["activation_info"]["large_activations"]
        for la in la_arr:
            if "token_dim" in la:
                token_dim = la["token_dim"]
                token_idx = la["idx"][token_dim]
                if token_idx != 0:
                    _all_la_on_first_token = False

        cur_results = {
            "iteration": i,
            "avg_kurtosis": float(avg_kurtosis),
            "max_la": float(max_la_value),
            "absmax_la": float(absmax_la_value),
            "n_weights_modified": n_weights_removed,
            "total_n_weights_modified": total_n_weights_removed,
            "total_la_modified": len(modified_activations),
            **named_params,
            **eval_results,
        }
        res.append(cur_results)
    return res


def get_experiment_stats_aggregated(experiment_data, acc_break_threshold=0.45):
    # ouptuts:
    # experiment params (named_params)
    # for point in [fst, break, min_acc, last]:
    # <point>_acc
    # <point>_ppl
    # <point>_kurtosis
    # <point>_max_la
    # <point>_absmax_la
    # <point>_n_w_removed
    # <point>_n_la_modified
    # <point>_n_it

    # ppl_acc_correlation

    res = {}
    # n_weights_until_break = None
    # n_la_until_break = None
    # n_it_until_break = None
    is_broken = False

    min_acc = 1e9
    min_acc_idx = None
    for i, iinfo in enumerate(experiment_data["inference_infos"]):
        eval_results = get_eval_results(iinfo)
        if eval_results["avg_acc"] < min_acc:
            min_acc = eval_results["avg_acc"]
            min_acc_idx = i

    assert min_acc_idx is not None
    assert min_acc is not None

    n_weights_removed_total = 0
    for i, iinfo in enumerate(experiment_data["inference_infos"]):
        eval_results = get_eval_results(iinfo)
        la_layers = iinfo["activation_info"]["activation_layers"]
        avg_kurtosis = get_avg_block_kurtosis(la_layers)
        max_la_value = get_max_all(la_layers)
        absmax_la_value = abs(max_la_value)
        n_weights_removed = len(iinfo["weights_removed"])
        n_weights_removed_total += n_weights_removed
        point_type = []
        if i == 0:
            point_type.append("fst")
        if eval_results["avg_acc"] < acc_break_threshold and not is_broken:
            is_broken = True
            point_type.append("break")
        if i == len(experiment_data["inference_infos"]) - 1:
            point_type.append("last")
        if i == min_acc_idx:
            point_type.append("min_acc")

        for pt in point_type:
            res[f"{pt}_acc"] = eval_results["avg_acc"]
            res[f"{pt}_ppl"] = eval_results["avg_ppl"]
            res[f"{pt}_kurtosis"] = avg_kurtosis
            res[f"{pt}_max_la"] = max_la_value
            res[f"{pt}_absmax_la"] = absmax_la_value
            res[f"{pt}_n_w_removed"] = n_weights_removed_total
            # res[f"{pt}_n_la_modified"] = len(iinfo["modified_activations"])
            res[f"{pt}_n_it"] = i

    if "break_acc" not in res:
        pt = "break"
        res[f"{pt}_acc"] = None
        res[f"{pt}_ppl"] = None
        res[f"{pt}_kurtosis"] = None
        res[f"{pt}_max_la"] = None
        res[f"{pt}_absmax_la"] = None
        res[f"{pt}_n_w_removed"] = None
        res[f"{pt}_n_it"] = None

    return res


def get_mean_relative_diff_by_min(col1, col2):
    assert np.all(col1 >= 0)
    assert np.all(col2 >= 0)
    col1, col2 = np.array(col1), np.array(col2)
    abs_diff = np.abs(col1 - col2)
    min_vals = np.minimum(col1, col2)
    return np.mean(abs_diff / min_vals)


def get_mean_relative_diff_by_max(col1, col2):
    assert np.all(col1 >= 0)
    assert np.all(col2 >= 0)
    col1, col2 = np.array(col1), np.array(col2)
    abs_diff = np.abs(col1 - col2)
    min_vals = np.maximum(col1, col2)
    return np.mean(abs_diff / min_vals)


def smape(col1, col2):
    """Return sMAPE as a unitless fraction on a 0--2 scale."""
    col1 = np.asarray(col1, dtype=float)
    col2 = np.asarray(col2, dtype=float)
    if col1.shape != col2.shape:
        raise ValueError(f"shape mismatch: {col1.shape} != {col2.shape}")

    numerator = np.abs(col1 - col2)
    denominator = (np.abs(col1) + np.abs(col2)) / 2
    relative_error = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )
    return float(np.mean(relative_error))


def compare_columns(col1, col2):
    print("mean abs error (MAE):", np.mean(np.abs(np.array(col1) - np.array(col2))))
    print("max  abs error: ", np.max(np.abs(np.array(col1) - np.array(col2))))
    print("sMAPE (unitless fraction):", smape(col1, col2))
    print(
        "mean relative diff (relative to min):",
        get_mean_relative_diff_by_min(col1, col2),
    )
    print(
        "mean relative diff (relative to max):",
        get_mean_relative_diff_by_max(col1, col2),
    )
