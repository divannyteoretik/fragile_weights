import copy

import torch
from util import log
from massive_weights import LALayerData, SingleLargeActivationInfo

from global_config import MAX_TOKENS_TO_CHECK
from util import get_maxtoken_data

from massive_weights import LALayerType

from massive_weights import ModelActivationData, LayerSelection, LayerIdx


# this function is just for logging purpose, we can use get_maxtoken_data directly
def get_maxtoken_activations(activations, token_dim):
    log.debug(f"getting maxtoken for {activations.shape}")
    log.debug(f"token_dim: {token_dim}, activations.shape: {activations.shape}")
    activations = get_maxtoken_data(activations, token_dim=token_dim)
    return activations


def get_activations_over_threshold(
    model_activation_data: ModelActivationData,
    maxtoken_only: bool,
    threshold: float,
    layer_selection: LayerSelection = None,
):
    # activations = layer_data.tensors["activations"].data
    # WARNING: do we have to use contiguous() here?
    tmp_la_arr = []

    for layer_idx in model_activation_data.traverse_layer_selection(layer_selection):
        layer_data = model_activation_data.get_layer(layer_idx)
        activations = layer_data.tensors["activations"].data.contiguous()

        if maxtoken_only:
            activations = get_maxtoken_activations(activations, layer_data.token_dim)

        out_abs = activations.abs()
        la_idxs_onedim = torch.nonzero(out_abs.flatten() > threshold).flatten()
        la_idxs = torch.stack(
            torch.unravel_index(la_idxs_onedim, activations.shape), dim=1
        )
        la_arr = model_activation_data.get_la_from_layer(layer_data, la_idxs)
        tmp_la_arr.extend(la_arr)

    return sorted(tmp_la_arr, key=lambda x: abs(x.value), reverse=True)


def get_topk_activations(
    model_activation_data: ModelActivationData,
    maxtoken_only: bool,
    n_topk: int,
    layer_selection: LayerSelection = None,
):
    tmp_la_arr = []
    # log.info(f"model_activation_data: {model_activation_data}")
    # log.info(f"traversing layer selection: {layer_selection}")
    for layer_data in model_activation_data.traverse_layer_selection(layer_selection):
        # activations = layer_data.tensors["activations"].data
        # WARNING: do we have to use contiguous() here?
        activations = layer_data.tensors["activations"].data.contiguous()

        if maxtoken_only:
            activations = get_maxtoken_activations(activations, layer_data.token_dim)

        token_dim = layer_data.token_dim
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
        top_K_la = torch.topk(out_abs.flatten(), k=k_to_get)
        top_K_la_idxs_onedim = top_K_la.indices
        top_K_la_idxs = torch.stack(
            torch.unravel_index(top_K_la_idxs_onedim, activations.shape), dim=1
        )

        top_K_la_arr = model_activation_data.get_la_from_layer(
            layer_data, top_K_la_idxs
        )
        tmp_la_arr.extend(top_K_la_arr)

    res = sorted(tmp_la_arr, key=lambda x: abs(x.value), reverse=True)
    return res[:n_topk]


def get_topk_activations_first_layer(
    model_activation_data: ModelActivationData,
    maxtoken_only: bool,
    n_topk: int,
    layer_selection: LayerSelection = None,
):
    tmp_la_arr = []
    for layer_data in model_activation_data.traverse_layer_selection(layer_selection):
        # activations = layer_data.tensors["activations"].data
        # WARNING: do we have to use contiguous() here?
        activations = layer_data.tensors["activations"].data.contiguous()

        if maxtoken_only:
            activations = get_maxtoken_activations(activations, layer_data.token_dim)

        token_dim = layer_data.token_dim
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
        top_K_la = torch.topk(out_abs.flatten(), k=k_to_get)
        top_K_la_idxs_onedim = top_K_la.indices
        top_K_la_idxs = torch.stack(
            torch.unravel_index(top_K_la_idxs_onedim, activations.shape), dim=1
        )

        top_K_la_arr = model_activation_data.get_la_from_layer(
            layer_data, top_K_la_idxs
        )
        tmp_la_arr.extend(top_K_la_arr)

    # sort by original LAs
    sorted_activations = sorted(tmp_la_arr, key=lambda x: abs(x.value), reverse=True)
    topk_activations = sorted_activations[:n_topk]

    res = []
    for la in topk_activations:
        tmp_layer_idx = copy.deepcopy(layer_data.layer_idx)
        tmp_layer_idx.block_idx = 0
        tmp_layer_data = model_activation_data.get_layer(tmp_layer_idx)
        la_from_layer = model_activation_data.get_la_from_layer(
            tmp_layer_data, [la.idx]
        )
        res.extend(la_from_layer)
    return res


def get_topk_activations_first_large_layer(
    model_activation_data: ModelActivationData,
    maxtoken_only: bool,
    n_topk: int,
    layer_selection: LayerSelection = None,
):
    tmp_la_arr = []
    topk_by_blocks = {layer_type: {} for layer_type in layer_selection.layer_type}
    for block_layer_idxs in layer_selection.get_layers_idxs_by_blocks(
        model_activation_data
    ):
        for layer_idx in block_layer_idxs:
            layer_data = model_activation_data.get_layer(layer_idx)
            # activations = layer_data.tensors["activations"].data
            # WARNING: do we have to use contiguous() here?
            activations = layer_data.tensors["activations"].data.contiguous()

            if maxtoken_only:
                activations = get_maxtoken_activations(
                    activations, layer_data.token_dim
                )

            token_dim = layer_data.token_dim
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
            top_K_la = torch.topk(out_abs.flatten(), k=k_to_get)
            top_K_la_idxs_onedim = top_K_la.indices
            top_K_la_idxs = torch.stack(
                torch.unravel_index(top_K_la_idxs_onedim, activations.shape), dim=1
            )

            block_idx = layer_idx.block_idx
            topk_by_blocks[layer_idx.layer_type][block_idx] = top_K_la_idxs

            top_K_la_arr = model_activation_data.get_la_from_layer(
                layer_data, top_K_la_idxs
            )
            tmp_la_arr.extend(top_K_la_arr)

    # log.info(f"topk_by_blocks: {topk_by_blocks}")
    # log.info(f"topk_by_blocks[LALayerType.ATTN_OUT]: {topk_by_blocks[LALayerType.ATTN_OUT]}")

    sorted_activations = sorted(tmp_la_arr, key=lambda x: abs(x.value), reverse=True)
    topk_activations = sorted_activations[:n_topk]

    res = []
    for la in topk_activations:
        # TODO: check that experts are handled correctly
        # choose the first block that have activation in its topk values
        # if we work with n_topk activations (not weights!) K=1, we go over maximums: find the first block that has activation with this index as a maximum
        for block_idx, block_topk_indexes in topk_by_blocks[la.layer_type].items():
            log.debug(
                f"la.idx: {la.idx}, layer_type: {la.layer_type}, block_topk_indexes: {block_topk_indexes.tolist()}"
            )
            idxs_tuple_arr = [tuple(idx.tolist()) for idx in block_topk_indexes]
            if la.idx in idxs_tuple_arr:
                log.debug(f"found la {la} in topk of block {block_idx}")
                tmp_layer_idx = LayerIdx(
                    block_idx=la.block_idx,
                    layer_type=la.layer_type,
                    expert_block_idx=la.expert_block_idx,
                )
                tmp_layer_idx.block_idx = block_idx
                tmp_layer_data = model_activation_data.get_layer(tmp_layer_idx)

                la_from_layer = model_activation_data.get_la_from_layer(
                    tmp_layer_data, [la.idx]
                )
                res.extend(la_from_layer)
                break
    return res
