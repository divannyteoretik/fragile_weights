import torch
from util import log
from massive_weights import LALayerData, SingleLargeActivationInfo

from global_config import MAX_TOKENS_TO_CHECK
from util import get_maxtoken_data


# this function is just for logging purpose, we can use get_maxtoken_data directly
def get_maxtoken_activations(activations, token_dim):
    log.debug(f"getting maxtoken for {activations.shape}")
    log.debug(f"token_dim: {token_dim}, activations.shape: {activations.shape}")
    activations = get_maxtoken_data(activations, token_dim=token_dim)
    return activations


def get_activations_over_threshold_idxs(
    layer_data: LALayerData, maxtoken_only: bool, threshold: float
):
    # activations = layer_data.tensors["activations"].data
    # WARNING: do we have to use contiguous() here?
    activations = layer_data.tensors["activations"].data.contiguous()

    if maxtoken_only:
        activations = get_maxtoken_activations(activations, layer_data.token_dim)

    out_abs = activations.abs()
    out_i = torch.nonzero(out_abs.flatten() > threshold).flatten()
    return out_i


def get_topk_activations_idxs(
    layer_data: LALayerData, maxtoken_only: bool, n_topk: int
):
    # activations = layer_data.tensors["activations"].data
    # WARNING: do we have to use contiguous() here?
    activations = layer_data.tensors["activations"].data.contiguous()

    if maxtoken_only:
        activations = get_maxtoken_activations(activations, layer_data.token_dim)

    token_dim = layer_data.token_dim
    n_tokens = activations.shape[token_dim]
    log.debug(f"activations shape: {activations.shape}, n_tokens: {n_tokens}")
    if n_tokens > MAX_TOKENS_TO_CHECK:
        raise ValueError(f"n_tokens ({n_tokens}) is greater than {MAX_TOKENS_TO_CHECK}")

    out_abs = activations.flatten().abs()

    # Usually we have shape like (batch_size, n_tokens, ...)
    # We may have large activations at repeating indices across different tokens
    # (say, we may have large activations at the same index in token 0 and 1).
    # Thus, we need to account for that and get extra amount of activations to
    # filter out the repeating ones. Since we don't have any guarantees on where
    # the repeating activations are, we need to get k*n_tokens activations in total
    # (the worst case: all activations are repeated across all tokens).
    k_to_get = n_topk * n_tokens
    k_to_get = min(k_to_get, out_abs.shape[0])
    out_top_K = torch.topk(out_abs.flatten(), k=k_to_get)
    out_top_K_idxs = out_top_K.indices
    log.debug(f"out_top_K_idxs: {out_top_K_idxs}")
    return out_top_K_idxs


def get_topk_activations(la_arr: list[SingleLargeActivationInfo], n_topk: int):
    la_arr = sorted(la_arr, key=lambda x: abs(x.value), reverse=True)
    la_arr = la_arr[:n_topk]
    log.debug(f"large_activations: {la_arr}")
    return la_arr
