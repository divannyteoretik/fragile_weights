import os

import numpy as np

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
# inputs = [-2000, -20, 20, 0]
# weights = [1,      1,  1, 1]
# result: {0: 2000} # the rest weights balance each other out
def get_weights_influence(inputs, weights):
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

    cur_out_sum = 0
    for i, summand in enumerate(out_summands_sorted):
        if cur_out_sum + summand > 0:
            if cur_out_sum < 0:
                weights_influence[out_summands_idxs[i]] = cur_out_sum + summand
            else:
                weights_influence[out_summands_idxs[i]] = summand
        cur_out_sum += summand
    weights_influence = dict(
        sorted(weights_influence.items(), key=lambda x: x[1], reverse=True)
    )
    weights_influence = {int(k): float(v) for k, v in weights_influence.items()}
    return weights_influence


@dataclass
class LargeActivationInfo:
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
class WeightInfo:
    layer_name: str
    idx: tuple[int, int]
    activation_value: torch.Tensor
    weight_value: torch.Tensor
    influence: float | None = None


def get_topk_maxinput_weights(large_activations, n_topk_weights):
    topk_weights = []
    for i, la in enumerate(large_activations):
        if i > n_topk_weights:
            break
        idx_k = int(torch.argmax(torch.abs(la.inputs)))
        idx_j = la.idx[-1]
        idx = (idx_k, idx_j)
        if la.weights_transposed:
            idx = (idx_j, idx_k)
        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].clone(),
            )
        )
    return topk_weights


def get_topk_influential_weights(large_activations, n_topk_weights):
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
                weight_value=la.weights[idx_k].clone(),
                influence=float(v),
            )
            all_influential_weights.append(weight_info)

    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    topk_influential_weights = all_influential_weights[:n_topk_weights]
    return topk_influential_weights


# massive weights is the whole weight row,
# so we need to return W.shape[1] * n_topk_weights weights
def get_topk_massive_weights(large_activations, n_topk_activations):
    res = []
    for la in large_activations[:n_topk_activations]:
        weights = []
        for idx_k in range(int(la.weights.shape[0])):
            idx_j = la.idx[-1]
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            w = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].clone(),
            )
            weights.append(w)
        res.extend(weights)
    return res


def get_topk_activations(
    model, model_inputs, n_topk_weights=10, skip_last_layers_proportion=0.0
):
    model.eval()
    all_activations_vals = {}

    large_activations: list[LargeActivationInfo] = []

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

            all_activations_vals[name] = activations.flatten()

            # np.save(f"{DUMP_DIR}/activations_{name}.npy", activations.cpu().numpy())
            # np.save(f"{DUMP_DIR}/weights_{name}.npy", weights.cpu().numpy())
            # np.save(f"{DUMP_DIR}/inputs_{name}.npy", inputs.cpu().numpy())
            out_abs = activations.abs()
            print("input shape: ", inputs.shape)
            print("weights shape: ", weights.shape)
            print("weights dtype: ", weights.dtype)
            print("inputs dtype: ", inputs.dtype)
            print("output shape: ", activations.shape)
            weights_transposed = not (weights.shape[0] == inputs.shape[-1])
            print("weights_transposed: ", weights_transposed)
            if weights_transposed:
                out_computed = inputs @ weights.T
            else:
                out_computed = inputs @ weights
            max_diff_with_computed = torch.abs(
                out_computed.flatten() - activations.flatten()
            ).max()
            # topk works for k under ~500
            # argsort works for any K but it's complexity is O(n log n)
            # out_top_K = torch.topk(out_abs.flatten(), k=n_topk_weights)
            # out_top_K_idxs = out_top_K.indices
            # out_top_K_vals = out_top_K.values

            out_top_K_idxs = torch.argsort(out_abs.flatten(), descending=True)[
                :n_topk_weights
            ]
            out_top_K_vals = out_abs.flatten()[out_top_K_idxs]
            print(
                f"{name} acitvation vals (min, max, mean, median): ",
                out_abs.min(),
                out_abs.max(),
                out_abs.mean(),
                out_abs.median(),
            )
            print(f"{name} top K vals: ", out_top_K_vals)
            print(f"{name} top K idxs: ", out_top_K_idxs)
            out_max_idxs = torch.stack(
                torch.unravel_index(out_top_K_idxs, out_abs.shape), dim=1
            )
            print(f"out_max_idxs: {out_max_idxs}")

            # for each activation value, store the corresponding massive weight (weight row) and input row
            for i, idx in enumerate(out_max_idxs):
                idx = [int(x) for x in idx.tolist()]
                # idx_copy = idx.copy()
                print(f"idx: {idx}")
                print("weights_transposed: ", weights_transposed)

                if weights_transposed:
                    cur_weights = weights[idx[-1], :].clone()
                else:
                    cur_weights = weights[:, idx[-1]].clone()

                cur_inputs = inputs[tuple(idx[:-1])].clone()

                # np.save(f"{DUMP_DIR}/{name}_weights_{idx[-1]}.npy", cur_weights.numpy())
                # np.save(f"{DUMP_DIR}/{name}_inputs_{idx[-1]}.npy", cur_inputs.numpy())
                cur_activation = activations[tuple(idx)]
                cur_computed_activation = cur_weights.flatten() @ cur_inputs.flatten()

                # it's useful for checking correctness during implementation,
                # but it breaks on fp16
                # diff = torch.abs(cur_activation - cur_computed_activation)
                # assert_info = f"activation: {cur_activation}, computed activation: {cur_computed_activation}, diff: {diff}, max_diff_with_computed: {max_diff_with_computed}"
                # assert diff < max_diff_with_computed + 1e-2, assert_info

                large_activations.append(
                    LargeActivationInfo(
                        layer_name=name,
                        idx=idx,
                        weights=cur_weights,
                        inputs=cur_inputs,
                        value=cur_activation,
                        weights_transposed=weights_transposed,
                    )
                )

                print("input shape: ", cur_inputs.shape)
                print("weights shape: ", cur_weights.shape)
                print("activation value:", cur_activation)
                print("computed activation value:", cur_computed_activation)
                print()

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
    activations_by_layers = np.array(activations_by_layers)
    print("overall shape: ", activations_by_layers.shape)

    np.save(f"{DUMP_DIR}/activations_by_layers.npy", activations_by_layers)

    # Remove hooks
    for h in hooks:
        h.remove()

    n_skip_layers = int(activations_by_layers.shape[0] * skip_last_layers_proportion)
    # should we skip the last layer for whatever reason?
    skip_layer_names = []
    if n_skip_layers > 0:
        skip_layer_names = list(all_activations_vals.keys())[-n_skip_layers:]

    activations_filtered = [
        la for la in large_activations if la.layer_name not in skip_layer_names
    ]
    activations_sorted = sorted(
        activations_filtered, key=lambda x: torch.abs(x.value), reverse=True
    )
    topk_activations_sorted = activations_sorted[:n_topk_weights]
    print(f"topk_activations_sorted: {topk_activations_sorted}")
    return topk_activations_sorted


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

        # Zero out the specified weight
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
