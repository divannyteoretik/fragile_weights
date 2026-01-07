import torch
from util import log
from massive_weights import WeightInfo, SingleLargeActivationInfo


def get_zeroing_weights(
    large_activations: list[SingleLargeActivationInfo], get_biases: bool = True
):
    all_influential_weights = []
    for la in large_activations:
        all_influential_weights.extend(
            la.get_weights_by_influence(get_biases=get_biases)
        )
    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights


# res = [get_weight_influence(w) for w in all_weights][:n_topk_weights]
def get_topk_influential_weights_global(
    large_activations: list[SingleLargeActivationInfo],
    n_topk_weights: int,
    get_biases: bool = True,
):
    all_influential_weights = []
    for la in large_activations:
        all_influential_weights.extend(
            la.get_weights_by_influence(get_biases=get_biases)
        )
    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights[:n_topk_weights]


# w_influence_arr = (list(get_weight_influence(largest_activation)) +
#                    list(get_weight_influence(second_largest_activation)) + ...)
# res = w_influence_arr[:n_topk_weights]
def get_topk_influential_weights(
    large_activations: list[SingleLargeActivationInfo],
    n_topk_weights: int,
    get_biases: bool = True,
):
    topk_influential_weights = []
    # log.info(f"large_activations: {large_activations}")
    for la in large_activations:
        influential_weights = la.get_weights_by_influence(get_biases=get_biases)

        for weight_info in influential_weights:
            topk_influential_weights.append(weight_info)
            if len(topk_influential_weights) >= n_topk_weights:
                break
        if len(topk_influential_weights) >= n_topk_weights:
            break

    # log.info(f"topk_influential_weights: {topk_influential_weights}")

    topk_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return topk_influential_weights


################################################################################
# WARNING: the below functions don't handle biases and might not work with
# layernorm layers
# I'm especially not sure about the maxinput functions
################################################################################


# inputs(I,:) @ weights(J,:).T = activations(I,J)
# or
# inputs(I,:) @ weights(:,J) = activations(I,J)
# K is index that goes over the row/column (`:` above)
def get_topk_maxinput_weights(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_weights = []
    for i, la in enumerate(large_activations):
        if i >= n_topk_weights:
            break

        # for each large activation, we go over weight row/column and find
        # the first non-zero weight because we might already removed weight
        # with the maximum input
        idx_j = int(la.idx[-1])
        idx_k_arr = torch.argsort(torch.abs(la.inputs), descending=True)
        for idx_k in idx_k_arr:
            idx = la.get_full_weight_index(idx_k)
            weight_val = la.weights[idx_k]
            if weight_val != 0:
                break

        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                type="weight",
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                activation_idx=la.idx,
            )
        )
    return topk_weights


def get_topk_maxinput_weights_global(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_weights = []

    topk_inputs = []
    # some weights might already be zero, so we need to take more inputs to be sure
    # that we don't process the same weight multiple times
    # WARNING: it works only with weight zeroing, and doesn't work with
    # general weight transformation (e.g., negation)
    n_topk_inputs_to_take = max(2 * n_topk_weights, 20)
    for la_idx, la in enumerate(large_activations):
        la_topk_inputs = torch.argsort(torch.abs(la.inputs), descending=True)[
            :n_topk_inputs_to_take
        ]
        for inp_idx, val in enumerate(la_topk_inputs):
            topk_inputs.append((la_idx, inp_idx, val))

    topk_inputs.sort(key=lambda x: abs(x[2]), reverse=True)
    log.info(f"n topk inputs: {len(topk_inputs)}")
    n_weights_added = 0
    for la_idx, inp_idx, val in topk_inputs:
        if n_weights_added >= n_topk_weights:
            break

        la = large_activations[la_idx]
        idx_k = int(inp_idx)
        idx = la.get_full_weight_index(idx_k)
        weight_val = la.weights[idx_k].detach().cpu()
        if weight_val == 0:
            continue
        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                type="weight",
                activation_value=val,
                weight_value=weight_val,
                activation_idx=la.idx,
            )
        )
        n_weights_added += 1
    log.info(f"topk_weights: {topk_weights}")
    return topk_weights


# massive weights is the whole weight row,
# so we need to return W.shape[1] * n_topk_activations weights
def get_massive_weights(large_activations: list[SingleLargeActivationInfo]):
    res = []
    # WARNING: we don't remove biases since they were not mentioned in the
    # "House of Cards..." paper
    for la in large_activations:
        weights = []
        # log.info(f"la.weights.shape: {la.weights.shape}")
        for idx_k in range(int(la.weights.shape[0])):
            idx = la.get_full_weight_index(idx_k)
            w = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                type="weight",
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                activation_idx=la.idx,
            )
            weights.append(w)
        res.extend(weights)
    return res
