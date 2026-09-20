import torch

from fragile_weights.act_based.layer_selection import LayerSelection
from fragile_weights.act_based.model_activation_data import (
    LayerIdx,
    ModelActivationData,
)
from fragile_weights.common import util
from fragile_weights.common.llm_util import (
    transformer_dim_reduction,
    transformer_reduction_dims,
)
from fragile_weights.common.util import log


# this function is just for logging purpose, we can use get_maxtoken_data directly
def get_maxtoken_activations(activations, token_dim):
    log.debug(f"getting maxtoken for {activations.shape}")
    log.debug(f"token_dim: {token_dim}, activations.shape: {activations.shape}")
    activations = util.get_maxtoken_data(activations, token_dim=token_dim)
    return activations


def get_activations_over_threshold(
    model_activation_data: ModelActivationData,
    maxtoken_only: bool,
    threshold: float,
    layer_selection: LayerSelection | None = None,
):
    # activations = layer_data.tensors["activations"].data
    # WARNING: do we have to use contiguous() here?
    tmp_la_arr = []

    for layer_data in model_activation_data.traverse_layer_selection(layer_selection):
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


def _recover_full_activation_idx(
    activations: torch.Tensor,
    reduced_idx: tuple[int, ...],
    reduce_dims: tuple[int, ...],
) -> tuple[int, ...]:
    """Recover where a retained coordinate reaches its maximum magnitude."""
    keep_dims = tuple(dim for dim in range(activations.ndim) if dim not in reduce_dims)
    if len(reduced_idx) != len(keep_dims):
        raise ValueError(
            f"reduced index {reduced_idx} does not match retained dimensions "
            f"{keep_dims} for shape {tuple(activations.shape)}"
        )

    selector: list[int | slice] = [slice(None)] * activations.ndim
    for dim, value in zip(keep_dims, reduced_idx, strict=True):
        selector[dim] = value

    source_values = activations[tuple(selector)].abs()
    source_flat_idx = source_values.flatten().argmax()
    source_idx = torch.unravel_index(source_flat_idx, source_values.shape)

    full_idx = [0] * activations.ndim
    for dim, value in zip(keep_dims, reduced_idx, strict=True):
        full_idx[dim] = value
    for dim, value in zip(reduce_dims, source_idx, strict=True):
        full_idx[dim] = int(value)
    return tuple(full_idx)


def get_topk_activations(
    model_activation_data: ModelActivationData,
    maxtoken_only: bool,
    n_topk: int,
    layer_selection: LayerSelection | None = None,
):
    tmp_la_arr = []
    model_name = model_activation_data.model_wrapper.model_type

    for layer_data in model_activation_data.traverse_layer_selection(layer_selection):
        activations = layer_data.tensors["activations"].data.contiguous()

        if maxtoken_only:
            activations = get_maxtoken_activations(activations, layer_data.token_dim)
            out_abs = activations.flatten().abs()
            k_to_get = min(n_topk, out_abs.numel())
            topk_flat_idxs = torch.topk(out_abs, k=k_to_get).indices
            full_idxs = torch.stack(
                torch.unravel_index(topk_flat_idxs, activations.shape), dim=1
            )
        else:
            reduced = transformer_dim_reduction(
                model_name, layer_data.layer_name, activations
            )
            reduce_dims = transformer_reduction_dims(
                model_name, layer_data.layer_name, activations
            )
            k_to_get = min(n_topk, reduced.numel())
            topk_reduced_idxs = torch.topk(reduced.flatten(), k=k_to_get).indices
            reduced_coordinates = torch.unravel_index(topk_reduced_idxs, reduced.shape)
            full_idxs = [
                _recover_full_activation_idx(
                    activations,
                    tuple(int(axis[position]) for axis in reduced_coordinates),
                    reduce_dims,
                )
                for position in range(k_to_get)
            ]

        tmp_la_arr.extend(
            model_activation_data.get_la_from_layer(layer_data, full_idxs)
        )

    res = sorted(tmp_la_arr, key=lambda x: abs(x.value), reverse=True)
    return res[:n_topk]


def get_topk_activations_first_layer(
    model_activation_data: ModelActivationData,
    maxtoken_only: bool,
    n_topk: int,
    layer_selection: LayerSelection | None = None,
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
        tmp_layer_idx = LayerIdx(
            block_idx=0,
            layer_type=la.layer_type,
            expert_block_idx=la.expert_block_idx,
        )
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
    layer_selection: LayerSelection | None = None,
):
    tmp_la_arr = []
    topk_by_blocks = {}
    selected_by_block = {}
    for layer in model_activation_data.traverse_layer_selection(layer_selection):
        selected_by_block.setdefault(layer.layer_idx.block_idx, []).append(
            layer.layer_idx
        )
    for block_idx in sorted(selected_by_block):
        block_layer_idxs = selected_by_block[block_idx]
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

            out_abs = activations.flatten().abs()

            # Usually we have shape like (batch_size, n_tokens, ...)
            # We may have large activations at repeating indices across different tokens
            # (say, we may have large activations at the same index in token 0 and 1).
            # Thus, we need to account for that and get extra amount of activations to
            # filter out the repeating ones. Since we don't have any guarantees on where
            # the repeating activations are, we need to get k*n_tokens activations in
            # total (the worst case: all activations are repeated across all tokens).
            k_to_get = n_topk * n_tokens
            k_to_get = min(k_to_get, out_abs.shape[0])
            top_K_la = torch.topk(out_abs.flatten(), k=k_to_get)
            top_K_la_idxs_onedim = top_K_la.indices
            top_K_la_idxs = torch.stack(
                torch.unravel_index(top_K_la_idxs_onedim, activations.shape), dim=1
            )

            block_idx = layer_idx.block_idx
            key = (layer_idx.layer_type, layer_idx.expert_block_idx)
            topk_by_blocks.setdefault(key, {})[block_idx] = top_K_la_idxs

            top_K_la_arr = model_activation_data.get_la_from_layer(
                layer_data, top_K_la_idxs
            )
            tmp_la_arr.extend(top_K_la_arr)

    # log.info(f"topk_by_blocks: {topk_by_blocks}")

    sorted_activations = sorted(tmp_la_arr, key=lambda x: abs(x.value), reverse=True)
    topk_activations = sorted_activations[:n_topk]

    res = []
    for la in topk_activations:
        # TODO: check that experts are handled correctly
        # choose the first block that have activation in its topk values
        # if we work with n_topk activations (not weights!) K=1, we go over maximums:
        # find the first block that has activation with this index as a maximum
        key = (la.layer_type, la.expert_block_idx)
        for block_idx, block_topk_indexes in topk_by_blocks[key].items():
            log.debug(
                f"la.idx: {la.idx}, layer_type: {la.layer_type}, "
                f"block_topk_indexes: {block_topk_indexes.tolist()}"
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


LA_SELECTION_FN_DICT = {
    "topk": get_topk_activations,
    "topk_first_layer": get_topk_activations_first_layer,
    "topk_first_large_layer": get_topk_activations_first_large_layer,
}
