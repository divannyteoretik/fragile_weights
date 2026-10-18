from __future__ import annotations

from dataclasses import dataclass

import torch

from fragile_weights.act_based.core import (
    LALayerType,
    SingleLargeActivationInfo,
    TransformerBlockActivationValue,
)
from fragile_weights.act_based.layer_selection import LayerSelection
from fragile_weights.act_based.model_wrapper import ModelWrapper
from fragile_weights.common import util
from fragile_weights.common.llm_util import transformer_dim_reduction
from fragile_weights.common.util import log
from fragile_weights.config.global_config import SaveActivationMode


def create_offsets(activation_shape, n_sublayers, dim=-1):
    if dim < 0:
        dim = len(activation_shape) + dim
    offset_template = [0] * len(activation_shape)
    stride = activation_shape[dim] // n_sublayers
    result = []
    for i in range(n_sublayers):
        offset = offset_template.copy()
        offset[dim] = i * stride
        result.append(tuple(offset))
    return result


@dataclass
class LayerIdx:
    block_idx: int
    layer_type: LALayerType | str
    expert_block_idx: int | None = None


@dataclass
class ModelTensor:
    # we store data of the particular tensor (say, ATTN_K)
    # even if it's a part of the larger tensor in the model
    # (e.g., ATTN_K is a part of attn_qkv tensor)
    # This data is like a pointer: we don't copy the whole tensor,
    # and when we modify it, we modify the original model tensor
    #
    # We store idx offset to get the index in the original model
    # tensor (so we can find and modify element by index without using
    # this class)
    data: torch.Tensor
    idx_offset: tuple[int, ...]


@dataclass
class LALayerData:
    # name of the layer (e.g., "0.mlp.down.0")
    layer_name: str

    layer_idx: LayerIdx

    # "weights"/"biases"/"activations"/"inputs" -> ModelTensor.
    # The "biases" entry is omitted for bias-free layers.
    tensors: dict[str, ModelTensor]

    is_w_transposed: bool = False

    # if we have 20 tokens,
    # [1, 20, 1024] -> `1`
    # [1, 4, 20, 1024] -> `-1`
    token_dim: int | None = None

    # we take argmax of all activations and get idx on the token dimension
    # for example, if the activations.shape is [1, 20, 1024] and the maximum is
    # [0, 1, 1023],
    # then the activation_argmax_tokenidx is `1`
    # if the activations.shape is [1, 4, 20, 1024] and the maximum is [0, 2, 3, 1023],
    # then the activation_argmax_tokenidx is `3`
    activation_argmax_tokenidx: int | None = None

    # max(abs(activations)), so we can log maximum across all activation layers
    # (even on blocks/layertypes where we don't remove activations)
    activation_maxabs: float | None = None


@dataclass
class ModelBlockLAData:
    layers: dict[LALayerType | str, LALayerData]
    # for now, only one sub-block is supported (expert layers)
    expert_blocks: list[ModelBlockLAData] | None = None


class ModelActivationData:
    blocks: list[ModelBlockLAData]

    def __init__(
        self,
        model_wrapper: ModelWrapper,
        la_hook_info_arr: list[dict],
    ):
        self.la_hook_info_arr = la_hook_info_arr
        model_blocks_data = []
        self.model_wrapper = model_wrapper

        experts_info = self.model_wrapper.experts_info

        if experts_info:
            expert_prefix = experts_info["prefix"]
            n_experts = experts_info["n_experts"]
            if not isinstance(expert_prefix, str) or not isinstance(n_experts, int):
                raise TypeError(
                    "Expert metadata requires a string prefix and integer count"
                )

        for block_idx, la_hook_info in enumerate(la_hook_info_arr):
            expert_blocks = None
            if experts_info:
                expert_block_layers = [{} for _ in range(n_experts)]
            log.debug(f"block_idx: {block_idx}")
            block_layers = {}
            # log.info(f"la_hook_info: {util.get_dict_structure(la_hook_info)}")
            for name, layer_activations in la_hook_info["activations"].items():
                # It's not straightforward: we store all hooked layers in this
                # structure.
                # When the layer is defined in the reverse_layer_map, we use
                # LaLayerType as a key
                # When it's defined in the model, we use its name from the model.
                # It's a mess in terms of types, but, in this way, we can store
                # all layers of the model (not just where we compute LargeActivations
                # and remove weights from) and compute stats for them.
                # It might be helpful: for example, we may forget or don't know about
                # some layer in the reverse_layer_map, but we still
                # will see that it has the largest activation in the model if it has it.

                if name in la_hook_info["sublayers"]:
                    sublayer_arr = la_hook_info["sublayers"][name]
                else:
                    log.info(f"name: {name} not in la_hook_info['sublayers']")
                    sublayer_arr = [name]

                n_sublayers = len(sublayer_arr)
                activation_val_arr = layer_activations.chunk(n_sublayers, dim=-1)
                activation_offset_arr = create_offsets(
                    layer_activations.shape, n_sublayers, -1
                )

                is_w_transposed = la_hook_info["w_transposed"][name]
                w_split_dim = 0 if is_w_transposed else 1
                full_weights = la_hook_info["weights"][name]
                w_val_arr = full_weights.chunk(n_sublayers, dim=w_split_dim)
                w_offset_arr = create_offsets(
                    full_weights.shape, n_sublayers, w_split_dim
                )

                inputs_val_arr = [
                    la_hook_info["inputs"][name] for _ in range(n_sublayers)
                ]
                inputs_offset_arr = [(0,) * inputs.ndim for inputs in inputs_val_arr]

                if la_hook_info["biases"][name] is not None:
                    full_biases = la_hook_info["biases"][name]
                    bias_val_arr = full_biases.chunk(n_sublayers, dim=-1)
                    bias_offset_arr = create_offsets(full_biases.shape, n_sublayers, -1)
                else:
                    bias_val_arr = [None] * n_sublayers
                    bias_offset_arr = [(0,)] * n_sublayers

                token_dim = model_wrapper.get_tokendim(len(activation_val_arr[0].shape))

                for i, sublayer in enumerate(sublayer_arr):
                    activations_val = activation_val_arr[i]

                    # Retain each layer maximum for unconditional global logging.
                    activations_maxabs = float(activations_val.detach().abs().amax())
                    activations_argmax = util.argmax_multidim(activations_val)
                    activation_argmax_tokenidx = activations_argmax[token_dim]

                    weights_val = w_val_arr[i]
                    bias_val = bias_val_arr[i]
                    inputs_val = inputs_val_arr[i]

                    weights_offset = w_offset_arr[i]
                    activation_offset = activation_offset_arr[i]
                    bias_offset = bias_offset_arr[i]
                    inputs_offset = inputs_offset_arr[i]

                    layer_idx = LayerIdx(block_idx=block_idx, layer_type=sublayer)
                    layer_data = LALayerData(
                        layer_name=f"{block_idx}.{name}",
                        tensors={
                            "activations": ModelTensor(
                                data=activations_val, idx_offset=activation_offset
                            ),
                            "weights": ModelTensor(
                                data=weights_val, idx_offset=weights_offset
                            ),
                            "inputs": ModelTensor(
                                data=inputs_val, idx_offset=inputs_offset
                            ),
                        },
                        is_w_transposed=is_w_transposed,
                        token_dim=token_dim,
                        activation_argmax_tokenidx=activation_argmax_tokenidx,
                        activation_maxabs=activations_maxabs,
                        layer_idx=layer_idx,
                    )
                    if bias_val is not None:
                        layer_data.tensors["biases"] = ModelTensor(
                            data=bias_val, idx_offset=bias_offset
                        )
                    if experts_info and name.startswith(expert_prefix):
                        # log.info(f"name: {name}, expert_prefix: {expert_prefix}")
                        expert_suffix = name[len(expert_prefix) + 1 :]
                        # log.info(f"expert_suffix: {expert_suffix}")
                        # log.info(f"sublayer: {sublayer}")
                        expert_idx = int(expert_suffix.split(".")[0])
                        assert sublayer not in expert_block_layers[expert_idx]
                        layer_data.layer_idx.expert_block_idx = expert_idx
                        expert_block_layers[expert_idx][sublayer] = layer_data
                    else:
                        block_layers[sublayer] = layer_data

            if experts_info:
                expert_blocks = [
                    ModelBlockLAData(layers=exp_layers)
                    for exp_layers in expert_block_layers
                ]

            # log.info(f"============= block_layers: {block_layers}")
            # log.info(f"============= expert_blocks: {expert_blocks}")
            model_blocks_data.append(
                ModelBlockLAData(layers=block_layers, expert_blocks=expert_blocks)
            )

        self.blocks = model_blocks_data

    def filter_repeating_activations(
        self, activation_arr: list[SingleLargeActivationInfo]
    ):
        added_idxs = set()
        log.info("==================== filtering repeating activations")
        res = []

        for la in activation_arr:
            token_dim = la.token_dim
            if token_dim is None:
                idx_no_token = tuple(la.idx)
            else:
                token_dim %= len(la.idx)
                idx_no_token = tuple(la.idx[:token_dim] + la.idx[token_dim + 1 :])
            activation_descr = (
                la.layer_name,
                la.layer_type,
                la.block_idx,
                la.expert_block_idx,
                idx_no_token,
            )
            log.debug(f"activation_descr: {activation_descr}, full idx: {la.idx}")
            if activation_descr in added_idxs:
                log.debug(
                    f"skipping repeating activation: {activation_descr},"
                    f"full idx: {la.idx}"
                )
                continue
            added_idxs.add(activation_descr)
            res.append(la)
        return res

    def get_all_activations_data(
        self,
        save_activation_mode: SaveActivationMode = SaveActivationMode.MAXTOKEN_ONLY,
        to_cpu: bool = False,
    ):
        if save_activation_mode == SaveActivationMode.NONE:
            return {}

        def get_layer_activations(
            layer_data: LALayerData,
            save_activation_mode: SaveActivationMode = SaveActivationMode.MAXTOKEN_ONLY,
            to_cpu: bool = False,
        ):
            activations = layer_data.tensors["activations"].data
            log.debug(f"getting maxtoken for {layer_data.layer_idx}")
            token_dim = self.model_wrapper.get_tokendim(len(activations.shape))
            if save_activation_mode == SaveActivationMode.MAXTOKEN_ONLY:
                activations = util.get_maxtoken_data(activations, token_dim=token_dim)
            elif save_activation_mode == SaveActivationMode.MAX_ACROSS_TOKENS:
                activations = activations.max(dim=token_dim).values
                activations.unsqueeze_(token_dim)
            if to_cpu:
                activations = activations.detach().cpu()
            return activations

        # for each block we have something like
        # {"layers": {NORM_SOMETHING: [...], ATTN_K: [...], },
        #  "experts": [{MLP_UP_PROJ: [...], MLP_DOWN_PROJ: [...], }],
        #             [{MLP_UP_PROJ: [...], MLP_DOWN_PROJ: [...], }],
        #             ...]
        # }
        res_blocks = [{"layers": {}, "experts": []} for _ in range(len(self.blocks))]
        for layer_data in self.traverse_all_layers():
            layer_idx = layer_data.layer_idx
            activations = get_layer_activations(
                layer_data, save_activation_mode, to_cpu
            )
            block_data = res_blocks[layer_idx.block_idx]
            if layer_idx.expert_block_idx is None:
                block_data["layers"][layer_idx.layer_type] = activations
            else:
                # it should work only because we traverse expert blocks in order
                if layer_idx.expert_block_idx == len(block_data["experts"]):
                    block_data["experts"].append({})
                block_data["experts"][layer_idx.expert_block_idx][
                    layer_idx.layer_type
                ] = activations
        # TODO: handle layers outside of blocks, too, e.g., the last norm in gemma3
        # we can make a dict for block and non-block layers:
        # {"blocks": res_blocks,
        #  "non_blocks": {"some_layer": [...], "another_layer": [...], }}
        return res_blocks

    def transformer_block_topk(self, k: int) -> list[TransformerBlockActivationValue]:
        """Return top-k block activations after reducing batch and token axes."""
        if k <= 0:
            return []
        candidates: list[TransformerBlockActivationValue] = []
        for layer in self.traverse_all_layers():
            activations = layer.tensors["activations"].data.detach()
            reduced = transformer_dim_reduction(
                self.model_wrapper.model_type,
                layer.layer_name,
                activations,
            )
            flat = reduced.flatten()
            layer_k = min(k, flat.numel())
            if layer_k == 0:
                continue
            topk = torch.topk(flat, k=layer_k)
            coordinates = torch.unravel_index(topk.indices, reduced.shape)
            layer_type = layer.layer_idx.layer_type
            layer_type_name = (
                layer_type.name
                if hasattr(layer_type, "name") and layer_type.name is not None
                else str(layer_type)
            )
            for position, value in enumerate(topk.values):
                candidates.append(
                    TransformerBlockActivationValue(
                        value=float(value),
                        index=tuple(int(axis[position]) for axis in coordinates),
                        layer_name=layer.layer_name,
                        layer_type=layer_type_name,
                        block_idx=layer.layer_idx.block_idx,
                        expert_block_idx=layer.layer_idx.expert_block_idx,
                    )
                )
        return sorted(candidates, key=lambda item: item.value, reverse=True)[:k]

    def log_activations_maxabs_info(self):
        max_info_arr = []
        max_vals_arr = []
        for layer_data in self.traverse_all_layers():
            assert layer_data.activation_maxabs is not None
            cur_max_abs = layer_data.activation_maxabs
            layer_idx = layer_data.layer_idx

            log.debug(
                f"{layer_idx.block_idx}_{layer_idx.layer_type} "
                f"{layer_data.activation_maxabs=}"
            )

            max_info = (
                layer_idx.block_idx,
                str(layer_idx.layer_type),
                cur_max_abs,
            )
            max_info_arr.append(max_info)
            max_vals_arr.append(cur_max_abs)

        max_info_sorted = sorted(max_info_arr, key=lambda x: x[2], reverse=True)
        log.info(f"top 10 large activations across ALL layers: {max_info_sorted[:10]}")

        aggregated_info = util.get_array_stats(max_vals_arr)
        log.info(f"info about MAXIMUM activations across ALL layers: {aggregated_info}")

    def __str__(self):
        blocks_str = "\n"
        for block in self.blocks:
            for layer_type, layer_data in block.layers.items():
                blocks_str += (
                    f"layer type: {layer_type}, layer_name: {layer_data.layer_name}\n"
                )
                blocks_str += f"act:   {layer_data.tensors['activations'].data.shape}, "
                blocks_str += f"{layer_data.tensors['activations'].idx_offset}\n"
                blocks_str += f"wgsts: {layer_data.tensors['weights'].data.shape}, "
                blocks_str += f"{layer_data.tensors['weights'].idx_offset}, "
                blocks_str += f"{layer_data.is_w_transposed}\n"
                blocks_str += f"inp:   {layer_data.tensors['inputs'].data.shape}, "
                blocks_str += f"{layer_data.tensors['inputs'].idx_offset}\n"
                if "biases" in layer_data.tensors:
                    blocks_str += f"biases: {layer_data.tensors['biases'].data.shape}, "
                    blocks_str += f"{layer_data.tensors['biases'].idx_offset}\n"
                blocks_str += "\n"
        return f"ModelActivationData(blocks={blocks_str})"

    def __repr__(self):
        return self.__str__()

    def get_la_from_layer(
        self,
        layer_data: LALayerData,
        la_idxs: torch.Tensor | list[tuple[int, ...]] | list[list[int]],
    ):
        large_activations = []

        layer_type = layer_data.layer_idx.layer_type
        block_idx = layer_data.layer_idx.block_idx
        expert_block_idx = layer_data.layer_idx.expert_block_idx

        # we don't copy data to "cpu" here
        activations = layer_data.tensors["activations"].data
        inputs = layer_data.tensors["inputs"].data
        weights = layer_data.tensors["weights"].data
        bias_tensor = layer_data.tensors.get("biases")
        biases = bias_tensor.data if bias_tensor is not None else None
        layer_name = layer_data.layer_name

        log.info(
            f"getting LAs from layer {layer_type} {layer_name}; "
            f"n_la_idxs: {len(la_idxs)}; "
            f"{activations.shape=}"
        )

        activation_offset = layer_data.tensors["activations"].idx_offset

        weights_transposed = layer_data.is_w_transposed

        token_dim = layer_data.token_dim

        # here is how we get the indexes:
        # massive_activation_ij = np.sum(input_row_i * weight_row_j)
        # input_row_idx = out_max_idxs[1] # index of input row that is used in
        # computation of the output value
        # weight_row_idx = out_max_idxs[2] # it's column in matmul but we
        # multiply by W.T, so it's row in the original weights
        # to find superweights, we need to find k=argmax(abs(input_row_i))
        # then, weights[j,k] is a superweight, and weights[j,:] is a massive
        # weights row

        for idx in la_idxs:
            if not isinstance(idx, torch.Tensor):
                idx = torch.tensor(idx)
            is_one_dimensional_weight = False
            if len(weights.shape) == 2:
                if weights_transposed:
                    la_weights = weights[idx[-1], :].detach().cpu()
                else:
                    la_weights = weights[:, idx[-1]].detach().cpu()
            elif len(weights.shape) == 1:
                is_one_dimensional_weight = True
                # WARNING: we take all weights for layernorms,
                # even though we should take only weights[idx[-1]]
                # TODO: fix this
                la_weights = weights.detach().cpu()
            else:
                raise ValueError(f"weights shape: {weights.shape}")

            la_inputs = inputs[tuple(idx[:-1])].detach().cpu()
            assert la_inputs.flatten().shape[0] == la_weights.flatten().shape[0], (
                f"la_inputs.flatten().shape: {la_inputs.flatten().shape}; "
                f"la_weights.flatten().shape: {la_weights.flatten().shape}"
            )
            la_value = activations[tuple(idx)].detach().cpu()

            la_bias = None
            if biases is not None:
                la_bias = biases[idx[-1]].detach().cpu()

            la = SingleLargeActivationInfo(
                layer_name=layer_name,
                layer_type=layer_type,
                block_idx=block_idx,
                idx=tuple(idx.tolist()),
                weights=la_weights,
                bias=la_bias,
                inputs=la_inputs,
                value=float(la_value),
                weights_transposed=weights_transposed,
                offset=activation_offset[-1],
                is_one_dimensional_weight=is_one_dimensional_weight,
                expert_block_idx=expert_block_idx,
                token_dim=token_dim,
            )
            if torch.any(la_weights == 0):
                log.debug(f"some weights are zero on activation: {la}")
            large_activations.append(la)
        return large_activations

    def traverse_layer_selection(self, layer_selection: LayerSelection | None = None):
        if layer_selection is None:
            yield from self.traverse_all_layers()
        else:
            layer_idxs = layer_selection.get_layers_idxs(self)
            for layer_idx in layer_idxs:
                yield self.get_layer(layer_idx)

    def traverse_block_layers(self, block_data: ModelBlockLAData):
        for layer_data in block_data.layers.values():
            yield layer_data

        expert_blocks = block_data.expert_blocks or []
        for _, expert_block_data in enumerate(expert_blocks):
            for layer_data in expert_block_data.layers.values():
                yield layer_data

    def compute_absmax_per_channel(self) -> list[dict]:
        """For every hooked sublayer, reduce |activation| across all dims except
        the last (channel) dim. Used by fragile_grads.py for the
        "do grad-fragile weights land on large-activation channels?" cross-check.

        Each LALayerData already exposes the per-sublayer slice of the activation
        (chunked along the last dim for fused layers), so the resulting
        `absmax` tensor has length `hidden_in_sublayer` — the same channel space
        the LA pipeline uses for that sublayer.
        """
        res: list[dict] = []
        for layer_data in self.traverse_all_layers():
            activations = layer_data.tensors["activations"].data
            if activations is None:
                continue
            abs_act = activations.detach().abs()
            ndim = abs_act.ndim
            reduce_dims = tuple(d for d in range(ndim) if d != ndim - 1)
            if reduce_dims:
                absmax = abs_act.amax(dim=reduce_dims)
            else:
                absmax = abs_act
            absmax = absmax.float().cpu()
            activation_offset = layer_data.tensors["activations"].idx_offset
            channel_offset = int(activation_offset[-1]) if len(activation_offset) else 0
            layer_type = layer_data.layer_idx.layer_type
            layer_type_name = (
                layer_type.name
                if hasattr(layer_type, "name") and layer_type.name is not None
                else str(layer_type)
            )
            res.append(
                {
                    "layer_name": layer_data.layer_name,
                    "block_idx": layer_data.layer_idx.block_idx,
                    "layer_type": layer_type_name,
                    "expert_block_idx": layer_data.layer_idx.expert_block_idx,
                    "weights_transposed": layer_data.is_w_transposed,
                    "offset": channel_offset,
                    "absmax": absmax,
                }
            )
        return res

    def traverse_all_layers(self):
        for block_data in self.blocks:
            yield from self.traverse_block_layers(block_data)
            # for layer_type, layer_data in block_data.layers.items():
            #     # if layer_type not in self.layer_types:
            #     #     continue
            #     # layer_idx = LayerIdx(block_idx=block_idx, layer_type=layer_type)
            #     yield layer_data

            # expert_blocks = block_data.expert_blocks or []
            # for expert_block_idx, expert_block_data in enumerate(expert_blocks):
            #     for layer_type, layer_data in expert_block_data.layers.items():
            #         # if layer_type not in self.layer_types:
            #         #     continue
            #         # layer_idx = LayerIdx(block_idx=block_idx,
            #         # expert_block_idx=expert_block_idx,
            #         # layer_type=layer_type)
            #         yield layer_data

    def get_layer(self, layer_idx: LayerIdx):
        block = self.blocks[layer_idx.block_idx]
        expert_idx = layer_idx.expert_block_idx
        if expert_idx is not None:
            if block.expert_blocks is None:
                raise ValueError(f"Block {layer_idx.block_idx} has no expert layers")
            return block.expert_blocks[expert_idx].layers[layer_idx.layer_type]
        else:
            return block.layers[layer_idx.layer_type]

    # TODO: LALayerType.MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION
    def get_large_activations(
        self,
        get_activations_fn,
    ):
        # large_activations = []
        # log.debug(f"n_blocks: {len(self.blocks)}")

        # selected_layer_idx_arr = layer_selection.get_layers_idxs(self)
        # log.info(f"selected layers: {selected_layer_idx_arr}")
        # for layer_idx in selected_layer_idx_arr:
        #     layer_data = self.get_layer(layer_idx)
        #     large_activations.extend(
        #         self.get_la_from_layer(layer_data, get_activations_idxs_fn)
        #     )
        large_activations = get_activations_fn(self)
        log.debug(f"large_activations: {large_activations}")

        # so we add largest values first, and skip smaller one when we filter
        # repeating activations
        # TODO: we can reduce computational complexity and remove this sorting
        #  by filtering each layer separately.
        # layer separately. It will work if we receive activations in descending
        # order of their values for each layer. It's already the case for torch.topk,
        # but I leave this sorting for now
        # just as a redundant operation
        log.info("sorting large activations by value")
        large_activations = sorted(
            large_activations, key=lambda x: abs(x.value), reverse=True
        )
        # WARNING: is it always necessary to filter repeating activations?
        size_before_filtering = len(large_activations)
        large_activations = self.filter_repeating_activations(large_activations)
        size_after_filtering = len(large_activations)
        log.info(
            f"size_before_filtering: {size_before_filtering}, "
            f"size_after_filtering: {size_after_filtering}"
        )

        return large_activations
