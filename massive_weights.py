import os

import numpy as np

import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM, AutoTokenizer

DUMP_DIR = "INFERENCE_DUMP"


def detect_massive_weights(model, model_inputs, n_topk_weights=5):
    model.eval()
    massive_weights_idxs = {}
    # activations = {}
    # inputs = {}
    # weights = {}
    # Register hooks on MLP (feed-forward) output layers
    def get_hook(name):
        def hook_fn(module, input, output):
            activations = output.detach()
            # input is a tuple: (input_tensor,)
            inputs = input[0].detach()
            weights = module.weight.detach()

            np.save(f"{DUMP_DIR}/activations_{name}.npy", activations.cpu().numpy())
            np.save(f"{DUMP_DIR}/weights_{name}.npy", weights.cpu().numpy())
            np.save(f"{DUMP_DIR}/inputs_{name}.npy", inputs.cpu().numpy())

            out_abs = activations.abs()
            out_top_K = torch.topk(out_abs.flatten(), k=n_topk_weights)
            print(f"{name} acitvation vals (min, max, mean, median): ", out_abs.min(), out_abs.max(), out_abs.mean(), out_abs.median())
            print(f"{name} top K vals: ", out_top_K.values)
            out_max_idxs = torch.stack(torch.unravel_index(out_top_K.indices, out_abs.shape), dim=1)
            print(f"{name} top K idxs: ", out_max_idxs)

            # massive_activation_ij = np.sum(input_row_i * weight_row_j)
            #
            # input_row_idx = out_max_idxs[1] # index of input row that is used in computation of the ouput value 
            # weight_row_idx = out_max_idxs[2] # it's column in matmul but we multiply by W.T, so it's row in the original weights
            # to find superweights, we need to find k=argmax(abs(input_row_i))
            # then, weights[j,k] is a superweight, and weights[j,:] is a massive weights row
            massive_weights_idxs[name] = out_max_idxs

        return hook_fn

    hooks = []
    # Check model architecture and access layers accordingly
    if hasattr(model, 'transformer'):  # GPT-2 style
        blocks = model.transformer.h
        mlp_attr = 'mlp'
        proj_attr = 'c_proj'
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):  # Llama style
        blocks = model.model.layers
        mlp_attr = 'mlp'
        proj_attr = 'down_proj'
    elif hasattr(model, 'model') and hasattr(model.model, 'decoder'):  # OPT style
        blocks = model.model.decoder.layers
        mlp_attr = 'fc2'
        proj_attr = ''  # OPT's fc2 is already the projection layer we want to hook
    else:
        raise ValueError("Unsupported model architecture")

    # Register hooks
    for i, block in enumerate(blocks):
        if proj_attr:  # For models with nested projection layers
            mlp = getattr(block, mlp_attr)
            proj = getattr(mlp, proj_attr)
            hooks.append(proj.register_forward_hook(get_hook(f"block_{i}.{mlp_attr}.{proj_attr}")))
        else:  # For OPT models where fc2 is directly the projection layer
            proj = getattr(block, mlp_attr)
            hooks.append(proj.register_forward_hook(get_hook(f"block_{i}.{mlp_attr}")))

    print("inferencing with inputs: ", model_inputs)

    if not os.path.exists(DUMP_DIR):
        os.makedirs(DUMP_DIR, exist_ok=True)

    with torch.no_grad():
        _ = model(**model_inputs)

    print("done inference")

    # Remove hooks
    for h in hooks:
        h.remove()

    return massive_weights_idxs