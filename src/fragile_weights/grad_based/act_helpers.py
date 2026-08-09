from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial

import torch
import torch.nn as nn

from fragile_weights.common import util
from fragile_weights.common.util import log
from fragile_weights.grad_based.parameter_filters import ModuleRole, get_module_role

# usually we don't see outliers on those layers anyway
# uncomment it if you want to exclude those layers
EXCLUDED_NAME_SUBSTRINGS = [
    # "wte",
    # "wpe",
    # "dropout",
    # "embed",
    # "rotary",
    # "lm_head"
]

DEFAULT_TOKENDIM_MAP = defaultdict(lambda: 1)
DEFAULT_TOKENDIM_MAP["gemma3_text"] = -2


def get_tokendim(model_name, t: torch.Tensor):
    activations_ndim = t.ndim
    assert activations_ndim >= 2, "activations_ndim must be >= 2"
    if activations_ndim == 2:
        return 0
    return DEFAULT_TOKENDIM_MAP[model_name]


@dataclass(frozen=True)
class ActivationValue:
    value: torch.Tensor
    index: int
    module_name: str
    role: ModuleRole


@dataclass
class ActivationTopKCollector:
    topk_k_to_collect: int

    topk_per_module: dict[str, list[ActivationValue]] = field(default_factory=dict)

    global_topk_values: list[ActivationValue] = field(default_factory=list)

    def set_hooks(self, module: nn.Module) -> None:
        # use the HF config model_type (e.g. "gemma3_text") rather than the
        # class name ("Gemma3ForCausalLM") so it matches DEFAULT_TOKENDIM_MAP
        self.model_name = getattr(
            getattr(module, "config", None), "model_type", module.__class__.__name__
        )

        self.output_embeddings = util.get_module_embeddings(module)

        self.registered_hooks = []
        for name, submodule in module.named_modules():
            # skip the root module (empty name) and non-leaf containers so we
            # only capture the actual activation-producing layers once
            if name == "" or len(list(submodule.children())) > 0:
                continue
            handle = submodule.register_forward_hook(partial(self.hook, name))
            self.registered_hooks.append(handle)

        self.norm_params = {}

    def hook(self, module_name: str, module: nn.Module, input: tuple, output) -> None:
        if isinstance(output, tuple):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            return

        if not output.is_floating_point():
            return

        if any(
            excluded_name in module_name for excluded_name in EXCLUDED_NAME_SUBSTRINGS
        ):
            return

        batch_dim = 0
        token_dim = get_tokendim(self.model_name, output)
        log.debug("model_name: %s, token_dim: %d", self.model_name, token_dim)
        # normalize (handles negative token_dim) and dedupe so the 2-D case,
        # where batch_dim and token_dim both resolve to 0, doesn't pass a
        # duplicate dim to amax
        reduce_dims = tuple({batch_dim % output.ndim, token_dim % output.ndim})
        module_role = get_module_role(module, module_name, self.output_embeddings)
        if module_role == ModuleRole.NORM and hasattr(module, "weight"):
            param = module.weight
            # log.info("norm module %s has param shape %s", module_name, param.shape)
            reduce_dims = tuple(range(output.ndim - param.ndim))
            self.norm_params[module_name] = param

        # collapse batch and token dims so each hidden channel is counted once;
        # `index` then refers to the hidden-channel index
        flat = output.detach().abs().amax(dim=reduce_dims).flatten()
        k = min(self.topk_k_to_collect, flat.numel())
        if k == 0:
            return
        topk_values = torch.topk(flat, k=k)
        bucket = self.topk_per_module.setdefault(module_name, [])
        for value, index in zip(topk_values.values, topk_values.indices):
            bucket.append(
                ActivationValue(
                    value=value.item(),
                    index=int(index.item()),
                    module_name=module_name,
                    role=module_role,
                )
            )

        # param1 = output
        # param2 = param1
        # out_shape = param1.shape
        # out_shape_reduced = out_shape[:reduce_dims[0]] + out_shape[reduce_dims[1]+1:]
        # k = min(self.topk_k_to_collect, torch.prod(torch.tensor(out_shape_reduced)))

        # def score_fn(param1, param2):
        #     orig_shape = param1.shape
        #     log.info("orig_shape: %s reduce_dims: %s", orig_shape, reduce_dims)
        #     vals = torch.abs(param1).amax(dim=reduce_dims)
        #     vals = vals.reshape(orig_shape)
        #     return vals

        # topk_val_idx_pairs = chunked_topk(parameter1=param1,
        #                            parameter2=param2,
        #                            score_fn=score_fn,
        #                            k=k, already_removed=set(),
        #                            )
        # # log.info("topk_val_idx_pairs: %s", topk_val_idx_pairs)
        # bucket = self.topk_per_module.setdefault(module_name, [])
        # for value, index in topk_val_idx_pairs:
        #     bucket.append(
        #         ActivationValue(
        #             value=value,
        #             index=index,
        #             module_name=module_name,
        #         )
        #     )

    def finalize(self) -> None:
        all_act_arr = [
            a for act_list in self.topk_per_module.values() for a in act_list
        ]
        all_act_arr.sort(key=lambda x: abs(x.value), reverse=True)
        self.global_topk_values = all_act_arr[: self.topk_k_to_collect]

        # for act in self.global_topk_values:
        #     log.info("global topk value: %s", act)
        #     if act.module_name in self.norm_params:
        #         param = self.norm_params[module_name]
        #         param_value = param[act.index]
        #         if param_value > 1:
        #             log.info("norm module %s has param value %f for activation with value %f", module_name, param_value, act.value)

        for handle in self.registered_hooks:
            handle.remove()
        self.registered_hooks = []
