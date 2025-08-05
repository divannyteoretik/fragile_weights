import torch
from util import log
from massive_weights import (
    WeightInfo,
    SingleLargeActivationInfo,
    LALayersConfig,
    get_activations_info,
    ModelWrapper,
)

# dumb check so we don't get a wrong dimension
# For example, if we have activation layer with shape [1, 22, 1152]
# and we take the last dimension as tokens, we will get an error.
# `102` because we might have something like [eos] + range(100) + [bos]
MAX_TOKENS_TO_CHECK = 102


def get_topk_activations(
    model_wrapper: ModelWrapper,
    model_inputs,
    n_topk: int,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = True,
):
    # TODO: Add token_dim to LALayerData,
    # then pass `map` (function that takes LALayerData and computes LA idxs on each layer)
    # and `reduce` (function that selects result LAs from LA list from all layers)
    # functions to get_activations_info, and use get_activations_info directly
    # in the compute_maxactivation_dynamics function (so we can get rid of this
    # get_topk_activations wrapper there)
    def get_activations_idxs_fn(activations):
        token_dim = model_wrapper.get_tokendim(len(activations.shape))
        n_tokens = activations.shape[token_dim]
        log.debug(f"activations shape: {activations.shape}, n_tokens: {n_tokens}")
        if n_tokens > MAX_TOKENS_TO_CHECK:
            raise ValueError(
                f"n_tokens ({n_tokens}) is greater than {MAX_TOKENS_TO_CHECK}"
            )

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

    activations_info = get_activations_info(
        model_wrapper,
        model_inputs,
        get_activations_idxs_fn,
        la_layers_config,
        process_maxtoken_only=process_maxtoken_only,
    )

    # We can look at the algorithm as on the map/reduce pattern:
    # the get_activations_idxs_fn is the map function (we apply it to each layer output),
    # and the below code is the reduce function (we apply it to the map outputs).
    # But it's not exactly the map/reduce since we get idxs in `map` phase, not Large Activations
    activations_info.large_activations = sorted(
        activations_info.large_activations, key=lambda x: abs(x.value), reverse=True
    )
    activations_info.large_activations = activations_info.large_activations[:n_topk]
    log.debug(
        f"activations_info.large_activations: {activations_info.large_activations}"
    )
    return activations_info


def get_activations_over_threshold(
    model_wrapper: ModelWrapper,
    model_inputs,
    threshold=2.0,
    process_maxtoken_only: bool = True,
):
    def get_activations_idxs_fn(activations):
        out_abs = activations.abs()
        out_i = torch.nonzero(out_abs.flatten() > threshold).flatten()
        return out_i

    activations_info = get_activations_info(
        model_wrapper,
        model_inputs,
        get_activations_idxs_fn,
        process_maxtoken_only=process_maxtoken_only,
    )

    return activations_info
