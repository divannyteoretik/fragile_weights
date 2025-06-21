import os
import numpy as np

import time
import torch
import torch.nn as nn
from dataclasses import dataclass
from enum import Enum

from transformers import AutoModelForCausalLM, AutoTokenizer

DUMP_DIR = "INFERENCE_DUMP"


# examples:
# inputs = [-2000, -40, 20, 0]
# weights = [1,      1,  1, 1]
# result: {0: 2000, 1:20}
#
# inputs = [-2000, -20, 20, 0, 0, 0, 0, 0]
# weights = [1,      1,  1, 1, 0, 0, 0, 0]
# result: {0: 2000} # the rest weights balance each other out
def get_weights_influence(inputs, weights, rest_activation_threshold=0):
    assert inputs.shape == weights.shape, (
        f"inputs.shape: {inputs.shape}, weights.shape: {weights.shape}"
    )
    inputs = inputs.flatten()
    weights = weights.flatten()
    weights_influence = {}
    out_summands = inputs.flatten() * weights.flatten()
    out = torch.sum(out_summands)
    if out < 0:
        out_summands = -out_summands
    out_summands_idxs = torch.argsort(out_summands)
    out_summands_sorted = out_summands[out_summands_idxs]
    # print("out_summands_sorted: ", out_summands_sorted[-10:])

    cur_out_sum = 0
    for i, summand in enumerate(out_summands_sorted):
        if cur_out_sum + summand > 0:
            if cur_out_sum < 0:
                weights_influence[out_summands_idxs[i]] = cur_out_sum + summand
            else:
                weights_influence[out_summands_idxs[i]] = summand
        # TODO: make this algorithm more flexible: instead of acquiring influences until
        # we cut activation to almost zero, we can compute weights/influences necessary to
        # cut activation to some threshold
        # if cur_out_sum + summand - rest_activation_threshold > 0:
        #     if cur_out_sum - rest_activation_threshold < 0:
        #         influence = out_summands_sorted[i] + cur_out_sum - rest_activation_threshold
        #         should_break = True
        #     else:
        #         influence = out_summands_sorted[i]
        #     weights_influence[out_summands_idxs[i]] = influence
        #     if should_break:
        #         break
        cur_out_sum += summand
    weights_influence = dict(
        sorted(weights_influence.items(), key=lambda x: x[1], reverse=True)
    )

    weights_influence = {int(k): float(v) for k, v in weights_influence.items()}
    return weights_influence


@dataclass
class SingleLargeActivationInfo:
    layer_name: str
    idx: list[int]
    weights: torch.Tensor
    inputs: torch.Tensor
    value: float
    weights_transposed: bool = True  # false for gpt2

    def __str__(self):
        return f"LargeActivationInfo(layer_name={self.layer_name}, value={self.value}, idx={self.idx}, weights_transposed={self.weights_transposed})"

    def __repr__(self):
        return self.__str__()


@dataclass
class ActivationInfo:
    large_activations: list[SingleLargeActivationInfo]

    # TODO: should it be a dict for different types of layers (up/down projection, etc.)?
    all_activations: np.ndarray


@dataclass
class WeightInfo:
    layer_name: str
    idx: tuple[int, int]
    activation_value: torch.Tensor
    weight_value: torch.Tensor
    influence: float | None = None


# I would like to have the following as a result of one experiment:
# (iteration, weights_removed, max_activation (or activation histogram), perplexity, cumulative_time_taken)


# We get an aray of InferenceInfo as a result of one experiment
# If we remove weights once during an experiment, we get an array with a single InferenceInfo element
# We keep only (new) weights removed in this iteration, without weights removed in previous iterations
# TODO: keep max_activation as LargeActivationInfo
# TODO?: keep all activations across all layers as an array
@dataclass
class InferenceInfo:
    iteration: int
    perplexity: float
    cumulative_time_taken: float
    weights_removed: list[WeightInfo]
    # max_activation: float
    activation_info: ActivationInfo
    # max_activation: SingleLargeActivationInfo


def compute_maxactivation_dynamics(
    model,
    model_inputs,
    get_activation_info_fn,
    get_weights_fn,
    eval_fn,
    n_iterations=100,
):
    print("model_inputs: ", model_inputs)

    inference_infos = []
    cumulative_time_taken = 0
    start_time = time.time()
    # removed_weights = []
    if eval_fn is not None:
        perplexity = eval_fn(model, model_inputs)
        print("perplexity: ", perplexity)

    activation_info = get_activation_info_fn(model, model_inputs)
    inference_infos.append(
        InferenceInfo(
            iteration=0,
            perplexity=perplexity,
            cumulative_time_taken=0,
            weights_removed=[],
            activation_info=activation_info,
        )
    )
    for i in range(1, n_iterations + 1):
        print(f"========== Iteration {i} ==========")
        activation_info = get_activation_info_fn(model, model_inputs)

        # WARNING: we assume that the first large activation is the max activation
        print("largest activation: ", activation_info.large_activations[0])
        new_weights_to_remove = get_weights_fn(activation_info.large_activations)

        remove_weights_from_model(model, new_weights_to_remove)
        perplexity = None
        if eval_fn is not None:
            perplexity = eval_fn(model, model_inputs)
            print("perplexity: ", perplexity)

        cumulative_time_taken += time.time() - start_time
        inference_infos.append(
            InferenceInfo(
                iteration=i,
                perplexity=perplexity,
                cumulative_time_taken=cumulative_time_taken,
                weights_removed=new_weights_to_remove,
                activation_info=activation_info,
            )
        )
    print("computed inference_infos")
    return inference_infos


def get_activation_dynamics_topk_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    skip_last_layers=0,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, skip_last_layers
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_influential_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_topkglobal_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    skip_last_layers=0,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, skip_last_layers
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights_global(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_influential_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_zeroing_topkactivations_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    skip_last_layers=0,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, skip_last_layers
        )

    def get_influential_weights_fn(large_activations):
        return get_zeroing_weights_global(large_activations)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_influential_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_massive_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    skip_last_layers=0,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, skip_last_layers
        )

    def get_massive_weights_fn(large_activations):
        return get_topk_massive_weights(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_massive_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_maxinput_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    skip_last_layers=0,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, skip_last_layers
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_maxinput_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_maxinputglobal_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    skip_last_layers=0,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, skip_last_layers
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights_global(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_maxinput_weights_fn,
        eval_fn,
        n_iterations,
    )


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
        idx_j = la.idx[-1]
        idx_k_arr = torch.argsort(torch.abs(la.inputs), descending=True)
        for idx_k in idx_k_arr:
            idx_k = int(idx_k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)

            weight_val = la.weights[idx_k]
            if weight_val != 0:
                break

        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
            )
        )
    return topk_weights


def get_topk_maxinput_weights_global(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_weights = []

    topk_inputs = []
    n_topk_inputs_to_take = max(2 * n_topk_weights, 20)
    for la_idx, la in enumerate(large_activations):
        la_topk_inputs = torch.argsort(torch.abs(la.inputs), descending=True)[
            :n_topk_inputs_to_take
        ]
        for inp_idx, val in enumerate(la_topk_inputs):
            topk_inputs.append((la_idx, inp_idx, val))

    topk_inputs.sort(key=lambda x: abs(x[2]), reverse=True)
    print("n topk inputs: ", len(topk_inputs))
    n_weights_added = 0
    for la_idx, inp_idx, val in topk_inputs:
        if n_weights_added >= n_topk_weights:
            break

        la = large_activations[la_idx]
        idx_k = int(inp_idx)
        idx = (idx_k, la.idx[-1])
        if la.weights_transposed:
            idx = (la.idx[-1], idx_k)
        weight_val = la.weights[idx_k].detach().cpu()
        if weight_val == 0:
            continue
        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=val,
                weight_value=weight_val,
            )
        )
        n_weights_added += 1
    print("topk_weights: ", topk_weights)
    return topk_weights


def get_zeroing_weights_global(large_activations: list[SingleLargeActivationInfo]):
    all_influential_weights = []
    for la in large_activations:
        influence = get_weights_influence(la.inputs, la.weights)
        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
            )
            all_influential_weights.append(weight_info)

    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights


def get_topk_influential_weights_global(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    all_influential_weights = []
    for la in large_activations:
        influence = get_weights_influence(la.inputs, la.weights)
        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
            )
            all_influential_weights.append(weight_info)

    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    topk_influential_weights = all_influential_weights[:n_topk_weights]
    return topk_influential_weights


def get_topk_influential_weights(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_influential_weights = []
    # print("large_activations: ", large_activations)
    for la in large_activations:
        # print("la: ", la)
        # print("la.inputs: ", len(la.inputs))
        # print("la.weights: ", len(la.weights))
        influence = get_weights_influence(la.inputs, la.weights)
        # print("influence: ", influence)

        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
            )
            topk_influential_weights.append(weight_info)
            if len(topk_influential_weights) >= n_topk_weights:
                break

        if len(topk_influential_weights) >= n_topk_weights:
            break

    print("topk_influential_weights: ", topk_influential_weights)

    topk_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return topk_influential_weights


def get_influential_weights(
    large_activations,
    rest_activation_threshold=0,
):
    all_influential_weights = []
    for la in large_activations:
        influence = get_weights_influence(
            la.inputs, la.weights, rest_activation_threshold
        )

        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
            )
            all_influential_weights.append(weight_info)

    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights


# massive weights is the whole weight row,
# so we need to return W.shape[1] * n_topk_weights weights
def get_topk_massive_weights(large_activations, n_topk_activations):
    res = []
    for la in large_activations[:n_topk_activations]:
        weights = []
        print(f"la.weights.shape: {la.weights.shape}")
        for idx_k in range(int(la.weights.shape[0])):
            idx_j = la.idx[-1]
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            w = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
            )
            weights.append(w)
        res.extend(weights)
    return res


def get_array_info(nparr, functions=[np.min, np.mean, np.median, np.max]):
    res = ""
    for func in functions:
        res += f"{func.__name__}: {func(nparr)}, "
    sorted_nparr = np.sort(nparr.flatten())
    res += f"n_elements: {nparr.size} "
    res += f"99 percentile: {np.percentile(nparr, 99)} "
    res += f"top 20: {sorted_nparr[-20:]} "
    res += f"top 50th: {sorted_nparr[-50]} "
    res += f"top 100th: {sorted_nparr[-100]} "
    res += f"top 500th: {sorted_nparr[-500]} "
    res += f"top 1000th: {sorted_nparr[-1000]} "
    res += f"top 2000th: {sorted_nparr[-2000]} "
    return res


def get_topk_activations(model, model_inputs, n_topk, skip_last_layers_ratio=0):
    def get_activations_idxs_fn(activations):
        # topk works for k under ~500
        # argsort works for any K but it's complexity is O(n log n)
        out_abs = activations.abs()
        if n_topk < 500:
            out_top_K = torch.topk(out_abs.flatten(), k=n_topk)
            out_top_K_idxs = out_top_K.indices
            # out_top_K_vals = out_top_K.values
        else:
            out_top_K_idxs = torch.argsort(out_abs.flatten(), descending=True)[:n_topk]
        # print(f"====out_top_K_idxs: {out_top_K_idxs}")
        return out_top_K_idxs

    activations_info = get_activations_info(
        model, model_inputs, get_activations_idxs_fn, skip_last_layers_ratio
    )

    activations_info.large_activations = activations_info.large_activations[:n_topk]

    return activations_info


def get_activations_over_threshold(model, model_inputs, threshold=2.0):
    def get_activations_idxs_fn(activations):
        # print("activations: ", activations)
        out_abs = activations.abs()
        out_i = torch.nonzero(out_abs.flatten() > threshold).flatten()
        # print(f"====out_i: {out_i}")
        return out_i

    activations_info = get_activations_info(
        model, model_inputs, get_activations_idxs_fn
    )

    return activations_info


def get_activations_info(
    model,
    model_inputs,
    get_activations_idxs_fn,
    skip_last_layers=0,
):
    model.eval()
    all_activations_vals = {}

    large_activations: list[SingleLargeActivationInfo] = []

    # Register hooks on MLP (feed-forward) output layers
    weights_transposed = True  # false for gpt2
    hooked_layers = []

    def get_hook(name):
        def hook_fn(module, input, output):
            hooked_layers.append(name)

            # We assume that all weights are multiplied in the same way:
            # either by W.T or by W
            nonlocal weights_transposed

            # Get device for materialization if needed
            device = next(module.parameters()).device
            print("Module device:", device)

            # Get tensors and move to CPU
            activations = output.detach().cpu()
            inputs = input[0].detach().cpu()
            weights = module.weight.detach().cpu()

            all_activations_vals[name] = activations.squeeze()

            # np.save(f"{DUMP_DIR}/activations_{name}.npy", activations.cpu().numpy())
            # np.save(f"{DUMP_DIR}/weights_{name}.npy", weights.cpu().numpy())
            # np.save(f"{DUMP_DIR}/inputs_{name}.npy", inputs.cpu().numpy())
            print("input shape: ", inputs.shape)
            print("weights shape: ", weights.shape)
            print("weights dtype: ", weights.dtype)
            print("inputs dtype: ", inputs.dtype)
            print("output shape: ", activations.shape)
            weights_transposed = not (weights.shape[0] == inputs.shape[-1])
            print("weights_transposed: ", weights_transposed)
            # if weights_transposed:
            #     out_computed = inputs @ weights.T
            # else:
            #     out_computed = inputs @ weights
            # max_diff_with_computed = torch.abs(
            #     out_computed.flatten() - activations.flatten()
            # ).max()

            activation_idxs = get_activations_idxs_fn(activations)
            out_max_idxs = torch.stack(
                torch.unravel_index(activation_idxs, activations.shape), dim=1
            )
            # print(f"out_max_idxs: {out_max_idxs}")

            # for each activation value, store the corresponding massive weight (weight row) and input row
            for i, idx in enumerate(out_max_idxs):
                idx = [int(x) for x in idx.tolist()]
                # idx_copy = idx.copy()
                # print(f"idx: {idx}")
                # print("weights_transposed: ", weights_transposed)

                if weights_transposed:
                    cur_weights = weights[idx[-1], :].detach().cpu()
                else:
                    cur_weights = weights[:, idx[-1]].detach().cpu()

                cur_inputs = inputs[tuple(idx[:-1])].detach().cpu()

                # np.save(f"{DUMP_DIR}/{name}_weights_{idx[-1]}.npy", cur_weights.numpy())
                # np.save(f"{DUMP_DIR}/{name}_inputs_{idx[-1]}.npy", cur_inputs.numpy())
                cur_activation = activations[tuple(idx)].detach().cpu()
                # cur_computed_activation = cur_weights.flatten() @ cur_inputs.flatten()

                # it's useful for checking correctness during implementation,
                # but it breaks on fp16
                # diff = torch.abs(cur_activation - cur_computed_activation)
                # assert_info = f"activation: {cur_activation}, computed activation: {cur_computed_activation}, diff: {diff}, max_diff_with_computed: {max_diff_with_computed}"
                # assert diff < max_diff_with_computed + 1e-2, assert_info

                large_activations.append(
                    SingleLargeActivationInfo(
                        layer_name=name,
                        idx=idx,
                        weights=cur_weights,
                        inputs=cur_inputs,
                        value=cur_activation,
                        weights_transposed=weights_transposed,
                    )
                )

                # print("input shape: ", cur_inputs.shape)
                # print("weights shape: ", cur_weights.shape)
                # print("activation value:", cur_activation)
                # print("computed activation value:", cur_computed_activation)
                # print()

            # massive_activation_ij = np.sum(input_row_i * weight_row_j)
            #
            # input_row_idx = out_max_idxs[1] # index of input row that is used in computation of the ouput value
            # weight_row_idx = out_max_idxs[2] # it's column in matmul but we multiply by W.T, so it's row in the original weights
            # to find superweights, we need to find k=argmax(abs(input_row_i))
            # then, weights[j,k] is a superweight, and weights[j,:] is a massive weights row
            # massive_weights_idxs[name] = out_max_idxs

        return hook_fn

    hooks = []
    # Get the correct blocks based on model architecture
    # Handle different model wrapping cases
    print("Model type:", type(model))
    if hasattr(model, "module"):  # Handle DataParallel
        print("Found DataParallel, unwrapping via .module")
        model = model.module
    elif hasattr(model, "_original_module"):  # Handle device_map="auto"
        print("Found _original_module, unwrapping...")
        model = model._original_module

    print("Base model type:", type(model))
    print("Base model attributes:", dir(model))

    if hasattr(model, "transformer"):  # GPT-2 style
        print("Detected GPT-2 style architecture")
        blocks = model.transformer.h
        mlp_attr = "mlp"
        proj_attr = "c_proj"
    elif hasattr(model, "model") and hasattr(model.model, "layers"):  # Llama style
        print("Detected Llama style architecture")
        blocks = model.model.layers
        mlp_attr = "mlp"
        proj_attr = "down_proj"
    elif hasattr(model, "model") and hasattr(model.model, "decoder"):  # OPT style
        print("Detected OPT style architecture")
        blocks = model.model.decoder.layers
        mlp_attr = "fc2"
        proj_attr = ""  # OPT's fc2 is already the projection layer we want to hook
    else:
        print("Model structure:")
        if hasattr(model, "model"):
            print("- Has 'model' attribute")
            print("  - model type:", type(model.model))
            print("  - model attributes:", dir(model.model))
        raise ValueError("Unsupported model architecture")

    # Register hooks
    for i, block in enumerate(blocks):
        if proj_attr:  # For models with nested projection layers
            mlp = getattr(block, mlp_attr)
            proj = getattr(mlp, proj_attr)
            # Only hook if the layer is actually used (not meta)
            if not proj.weight.is_meta:
                hooks.append(
                    proj.register_forward_hook(
                        get_hook(f"block_{i}.{mlp_attr}.{proj_attr}")
                    )
                )
            else:
                print(
                    f"Skipping hook for block_{i}.{mlp_attr}.{proj_attr} - meta tensor detected"
                )
        else:  # For OPT models where fc2 is directly the projection layer
            proj = getattr(block, mlp_attr)
            # Only hook if the layer is actually used (not meta)
            if not proj.weight.is_meta:
                hooks.append(
                    proj.register_forward_hook(get_hook(f"block_{i}.{mlp_attr}"))
                )
            else:
                print(f"Skipping hook for block_{i}.{mlp_attr} - meta tensor detected")

    print("inferencing with inputs: ", model_inputs)

    if not os.path.exists(DUMP_DIR):
        os.makedirs(DUMP_DIR, exist_ok=True)

    with torch.no_grad():
        _ = model(**model_inputs)

    activations_by_layers = []
    for name, activations in all_activations_vals.items():
        activations_by_layers.append(activations.cpu().numpy())
        print(
            f"name: {name}, shape: {activations.shape}, max abs: {activations.abs().max()}"
        )
    layer_names_as_in_exec = [*all_activations_vals.keys()]
    n_layers_to_skip = 0
    print("skip_last_layers: ", skip_last_layers)
    if skip_last_layers > 1:
        n_layers_to_skip = int(skip_last_layers)
    elif skip_last_layers > 0:
        n_layers_to_skip = int(len(layer_names_as_in_exec) * skip_last_layers)
    if n_layers_to_skip > 0:
        layers_to_skip = layer_names_as_in_exec[-n_layers_to_skip:]
        print("skipping layers: ", layers_to_skip)
        large_activations = [
            la for la in large_activations if la.layer_name not in layers_to_skip
        ]

    activations_by_layers = np.array(activations_by_layers)
    print(f"activations_by_layers: {get_array_info(activations_by_layers)}")
    print(
        f"activations_by_layers (abs): {get_array_info(np.abs(activations_by_layers))}"
    )

    # np.save(f"{DUMP_DIR}/activations_by_layers.npy", activations_by_layers)

    # Remove hooks
    for h in hooks:
        h.remove()

    large_activations_sorted = sorted(
        large_activations, key=lambda x: torch.abs(x.value), reverse=True
    )

    return ActivationInfo(
        large_activations=large_activations_sorted,
        all_activations=activations_by_layers,
    )


def transform_weights(model, weightinfo_arr: list[WeightInfo], transform_fn):
    # Get the correct blocks based on model architecture
    # Handle different model wrapping cases
    if hasattr(model, "module"):  # Handle DataParallel
        model = model.module
    elif hasattr(model, "_original_module"):  # Handle device_map="auto"
        model = model._original_module

    if hasattr(model, "transformer"):  # GPT-2 style
        blocks = model.transformer.h
        mlp_attr = "mlp"
        proj_attr = "c_proj"
    elif hasattr(model, "model") and hasattr(model.model, "layers"):  # Llama style
        blocks = model.model.layers
        mlp_attr = "mlp"
        proj_attr = "down_proj"
    elif hasattr(model, "model") and hasattr(model.model, "decoder"):  # OPT style
        blocks = model.model.decoder.layers
        mlp_attr = "fc2"
        proj_attr = ""  # OPT's fc2 is already the projection layer
    else:
        raise ValueError("Unsupported model architecture")

    for weightinfo in weightinfo_arr:
        # print("transforming weight: ", weightinfo)
        # Parse the layer name to get block index and attributes
        # Expected format: "block_0.mlp.c_proj" or "block_0.fc2"
        parts = weightinfo.layer_name.split(".")
        block_idx = int(parts[0].split("_")[1])

        # Get the correct layer based on architecture
        if proj_attr:  # For GPT-2 and Llama
            layer = getattr(getattr(blocks[block_idx], mlp_attr), proj_attr)
        else:  # For OPT
            layer = getattr(blocks[block_idx], mlp_attr)

        with torch.no_grad():
            # WARNING: check that the weight values are the same at the first transformation
            # print("model weight value: ", layer.weight[weightinfo.idx])
            # print("weight value: ", weightinfo.weight_value)
            # print("transformed weight value: ", transform_fn(weightinfo.weight_value))
            layer.weight[weightinfo.idx] = transform_fn(weightinfo.weight_value)

    return model


def remove_weights_from_model(model, weightinfo_arr: list[WeightInfo]):
    print(f"removing {len(weightinfo_arr)} weights from model")

    def transform_fn(x):
        return 0

    return transform_weights(model, weightinfo_arr, transform_fn)


def restore_weights_to_model(model, weightinfo_arr: list[WeightInfo]):
    print(f"restoring {len(weightinfo_arr)} weights to model")

    def transform_fn(x):
        return x

    return transform_weights(model, weightinfo_arr, transform_fn)
