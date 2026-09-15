from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fragile_weights.act_based.model_activation_data import (
        LayerIdx,
        ModelActivationData,
    )


import numpy as np

from fragile_weights.act_based.model_wrapper import LALayerType
from fragile_weights.common.util import log


class LayerSelection(ABC):
    @abstractmethod
    def get_layers_idxs(
        self, model_activation_data: ModelActivationData
    ) -> list[LayerIdx]:
        pass

    def get_layers_idxs_by_blocks(
        self, model_activation_data: ModelActivationData
    ) -> list[list[LayerIdx]]:
        layer_idx_arr = self.get_layers_idxs(model_activation_data)
        layer_idxs_dict = defaultdict(list)
        for layer_idx in layer_idx_arr:
            layer_idxs_dict[layer_idx.block_idx].append(layer_idx)
        return list(layer_idxs_dict.values())


@dataclass
class SimpleLayerSelection(LayerSelection):
    layer_type: LALayerType
    # e.g., 0.5 means the first 50% of the blocks are hooked
    selection_ratio: float

    def get_layers_idxs(self, model_activation_data: ModelActivationData):
        n_total_blocks = len(model_activation_data.blocks)
        log.info(f"n_total_blocks in the model: {n_total_blocks}")
        n_hooked_blocks = int(np.round(n_total_blocks * self.selection_ratio))
        log.info(f"hooking the first {n_hooked_blocks} blocks")

        layer_idxs = []
        for layer_data in model_activation_data.traverse_all_layers():
            layer_idx = layer_data.layer_idx
            if layer_idx.block_idx > n_hooked_blocks:
                log.debug(
                    f"skipping layer {layer_idx} since it's after the "
                    f"{n_hooked_blocks}th block"
                )
                continue
            if (
                not isinstance(layer_idx.layer_type, LALayerType)
                or layer_idx.layer_type not in self.layer_type
            ):
                log.debug(
                    f"skipping layer {layer_idx} since it's not of type "
                    f"{self.layer_type}"
                )
                continue
            layer_idxs.append(layer_idx)
            log.debug(f"adding layer {layer_idx} to the list")
        return layer_idxs
