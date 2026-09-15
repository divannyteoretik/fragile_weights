import torch

from fragile_weights.act_based.core import SingleLargeActivationInfo, WeightInfo
from fragile_weights.common.util import log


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
        if la.inputs is None or la.weights is None:
            raise ValueError(
                f"{la.layer_name}: captured inputs and weights are required"
            )
        _idx_j = int(la.idx[-1])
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
        if la.inputs is None or la.weights is None:
            raise ValueError(
                f"{la.layer_name}: captured inputs and weights are required"
            )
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
        if la.weights is None:
            raise ValueError(f"{la.layer_name}: captured weights are required")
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
        if la.weights is None:
            raise ValueError(f"{la.layer_name}: captured weights are required")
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


# def get_weights_by_influence(
#     la: LargeActivation, get_biases: bool = True
# ) -> list[WeightEdit]:
#     """Return the weight (and optionally bias) entries that, if zeroed, would
#     most reduce `la.value`. For norm layers (`is_one_dim=True`), there's a
#     single weight channel + a single bias — both returned. For 2-D layers, we
#     rank `inputs[k] * weights[k]` summands by how much each contributes to
#     pushing the output toward zero, and emit one edit per influential weight.
#     """
#     view = la.view

#     if view.is_one_dim:
#         j = int(la.idx[-1])
#         w_full = view.weight
#         b_full = view.bias

#         edits: list[WeightEdit] = [
#             WeightEdit(
#                 view=view,
#                 param_name=view.weight_param_name,
#                 type="weight",
#                 full_idx=full_weight_idx(view, j, 0),
#                 activation_idx=tuple(la.idx),
#                 activation_value=la.value,
#                 weight_value=w_full[j].detach().cpu(),
#                 influence=abs(la.value),
#             )
#         ]
#         if get_biases and b_full is not None:
#             edits.append(
#                 WeightEdit(
#                     view=view,
#                     param_name=view.bias_param_name,
#                     type="bias",
#                     full_idx=full_bias_idx(view, j),
#                     activation_idx=tuple(la.idx),
#                     activation_value=la.value,
#                     weight_value=b_full[j].detach().cpu(),
#                     influence=abs(float(b_full[j])),
#                 )
#             )
#         return edits

#     # 2-D path.
#     j = int(la.idx[-1])
#     weights_row = _la_row_at(view, j).flatten()
#     inputs_t = view.inputs
#     if inputs_t is None:
#         raise ValueError(
#             f"view {view.name} has no captured inputs; "
#             "did you call capture_activation_pass()?"
#         )
#     inputs_for_la = inputs_t[tuple(int(i) for i in la.idx[:-1])].flatten()
#     assert inputs_for_la.shape == weights_row.shape, (
#         f"inputs.shape {inputs_for_la.shape} != weights.shape {weights_row.shape} "
#         f"for view {view.name}"
#     )

#     bias_view = view.bias
#     bias_scalar = bias_view[j] if bias_view is not None else torch.tensor(0.0)

#     out_summands = inputs_for_la * weights_row
#     out_total = float(torch.sum(out_summands).item())
#     out_with_bias = out_total + float(bias_scalar.item())
#     bias_same_sign = (out_with_bias < 0 and bias_scalar.item() < 0) or (
#         out_with_bias > 0 and bias_scalar.item() > 0
#     )

#     if out_with_bias < 0:
#         out_summands = -out_summands

#     sorted_idxs = torch.argsort(out_summands)
#     sorted_summands = out_summands[sorted_idxs]

#     influences: dict[int, float] = {}
#     running = 0.0
#     for i in range(sorted_summands.numel()):
#         s = float(sorted_summands[i].item())
#         new_running = running + s
#         if new_running > 0:
#             influences[int(sorted_idxs[i].item())] = (
#                 float(new_running) if running < 0 else s
#             )
#         running = new_running

#     edits = []
#     for k, influence in influences.items():
#         edits.append(
#             WeightEdit(
#                 view=view,
#                 param_name=view.weight_param_name,
#                 type="weight",
#                 full_idx=full_weight_idx(view, j, k),
#                 activation_idx=tuple(la.idx),
#                 activation_value=la.value,
#                 weight_value=weights_row[k].detach().cpu(),
#                 influence=influence,
#             )
#         )

#     if (
#         get_biases
#         and bias_view is not None
#         and float(bias_scalar.item()) != 0.0
#         and bias_same_sign
#     ):
#         edits.append(
#             WeightEdit(
#                 view=view,
#                 param_name=view.bias_param_name,
#                 type="bias",
#                 full_idx=full_bias_idx(view, j),
#                 activation_idx=tuple(la.idx),
#                 activation_value=la.value,
#                 weight_value=bias_scalar.detach().cpu(),
#                 influence=abs(float(bias_scalar.item())),
#             )
#         )

#     edits.sort(
#         key=lambda e: e.influence if e.influence is not None else 0.0, reverse=True
#     )
#     return edits


WEIGHT_FN_DICT = {
    "zeroing": get_zeroing_weights,
    "topk_influential": get_topk_influential_weights,
    "topk_maxinput": get_topk_maxinput_weights,
    "topk_maxinput_global": get_topk_maxinput_weights_global,
    "massive": get_massive_weights,
}
