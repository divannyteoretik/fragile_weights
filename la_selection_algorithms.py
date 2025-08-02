import torch
from util import log
from massive_weights import (
    WeightInfo,
    SingleLargeActivationInfo,
    LALayersConfig,
    get_activations_info,
    filter_repeating_activations,
)


def get_topk_activations(
    model,
    model_inputs,
    n_topk,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = True,
):
    def get_activations_idxs_fn(activations):
        # TODO: check we have tokens dimension only when len(shape) is 3
        if len(activations.shape) == 3:
            n_tokens = activations.shape[1]
        else:
            n_tokens = 1
        out_abs = activations.flatten().abs()

        # If we work with multiple tokens, we have an additional dimension in the
        # `activations` tensor:
        # (batch_size, n_tokens, ...)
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
        model,
        model_inputs,
        get_activations_idxs_fn,
        la_layers_config,
        process_maxtoken_only=process_maxtoken_only,
    )

    # We can look at the algorithm as on the map/reduce pattern:
    # the get_activations_idxs_fn is the map function (we apply it to each layer output),
    # and the below code is the reduce function (we apply it to the map outputs).
    # TODO: should we write the below code as a function, and pass the 'reduce' function
    # as an argument to the get_activations_info function?
    size_before_filtering = len(activations_info.large_activations)
    activations_info.large_activations = filter_repeating_activations(
        activations_info.large_activations
    )
    size_after_filtering = len(activations_info.large_activations)
    log.info(
        f"size_before_filtering: {size_before_filtering}, size_after_filtering: {size_after_filtering}"
    )

    activations_info.large_activations = sorted(
        activations_info.large_activations, key=lambda x: abs(x.value), reverse=True
    )
    activations_info.large_activations = activations_info.large_activations[:n_topk]
    log.debug(
        f"activations_info.large_activations: {activations_info.large_activations}"
    )
    return activations_info


def get_activations_over_threshold(
    model, model_inputs, threshold=2.0, process_maxtoken_only: bool = True
):
    def get_activations_idxs_fn(activations):
        out_abs = activations.abs()
        out_i = torch.nonzero(out_abs.flatten() > threshold).flatten()
        return out_i

    activations_info = get_activations_info(
        model,
        model_inputs,
        get_activations_idxs_fn,
        process_maxtoken_only=process_maxtoken_only,
    )

    return activations_info
