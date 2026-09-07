from collections import defaultdict
from functools import partial
from typing import Any, Callable

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from fragile_weights.common import util
from fragile_weights.grad_based.base.parameter_filters import (
    ModuleRole,
    get_module_role,
)

# usually we don't see outliers on those layers anyway
# dropout activations during eval are just repetition of the same values
# we comment out those layers for now (except for dropout),
# uncomment them if you want to exclude them
EXCLUDED_NAME_SUBSTRINGS = [
    # "wte",
    # "wpe",
    "dropout",
    ".activation",  # for resnet
    # "embed",
    # "rotary",
    # "lm_head"
]

DEFAULT_TOKENDIM_MAP = defaultdict(lambda: 1)
DEFAULT_TOKENDIM_MAP["gemma3_text"] = -2

DimReductionFn = Callable[[str, str, torch.Tensor], torch.Tensor]
ActivationForwardFn = Callable[[nn.Module, Any], Any]


def transformer_dim_reduction(
    model_name: str, module_name: str, activations: torch.Tensor
) -> torch.Tensor:
    """Reduce batch/token axes while retaining activation coordinates.

    Transformer activations generally use `[batch, token, feature]`. Four-
    dimensional q/k activations use `[batch, head, token, feature]` in Gemma
    3 and `[batch, token, head, feature]` in the other supported families.
    """
    if activations.ndim < 2:
        raise ValueError(
            f"expected at least 2 dimensions for {module_name}, "
            f"got shape {tuple(activations.shape)}"
        )
    if activations.ndim == 2:
        reduce_dims = (0,)
    elif activations.ndim == 3:
        reduce_dims = (0, 1)
    elif activations.ndim == 4:
        token_dim = DEFAULT_TOKENDIM_MAP[model_name] % activations.ndim
        reduce_dims = (0, token_dim)
    else:
        raise ValueError(
            f"no default activation layout for {module_name} with shape "
            f"{tuple(activations.shape)}"
        )
    return activations.abs().amax(dim=reduce_dims)


def batch_reduction_fn(
    model_name: str, module_name: str, activations: torch.Tensor
) -> torch.Tensor:
    return activations.abs().amax(dim=0)


class ActivationValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float
    index: tuple[int, ...]
    module_name: str
    role: ModuleRole


class ActivationTopKCollector(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    topk_k_to_collect: int

    _model: nn.Module | None = PrivateAttr(default=None)
    # A function used directly as a PrivateAttr default acts as a descriptor and
    # is bound to the collector. Use None as the class-level default and assign
    # the callback to the instance in __init__ instead.
    _dim_reduction_fn: DimReductionFn | None = PrivateAttr(default=None)
    _forward_fn: ActivationForwardFn | None = PrivateAttr(default=None)

    # filled by `set_hooks`, not passed to constructor
    _norm_params: dict[str, Any] = PrivateAttr(default_factory=dict)
    _model_name: str = PrivateAttr(default="")
    _output_embeddings: nn.Module | None = PrivateAttr(default=None)
    _registered_hooks: list[Any] = PrivateAttr(default_factory=list)

    # the result, filled by collect
    topk_per_module: dict[str, list[ActivationValue]] = Field(default_factory=dict)

    def __init__(
        self,
        *,
        model: nn.Module | None = None,
        dim_reduction_fn: DimReductionFn = batch_reduction_fn,
        forward_fn: ActivationForwardFn | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._model = model
        self._dim_reduction_fn = dim_reduction_fn
        self._forward_fn = forward_fn
        if model is not None:
            self._model_name = getattr(
                getattr(model, "config", None),
                "model_type",
                model.__class__.__name__,
            )
            self._output_embeddings = util.get_module_embeddings(model)

    def collect(self, data: Any) -> None:
        if self._model is None:
            raise RuntimeError("model is not set")
        was_training = self._model.training
        self._model.eval()
        try:
            self.set_hooks()
            with torch.inference_mode():
                if self._forward_fn is None:
                    self._model(**data)
                else:
                    self._forward_fn(self._model, data)
        finally:
            self.remove_hooks()
            self._model.train(was_training)

    def set_hooks(self) -> None:
        if self._model is None:
            raise RuntimeError("a deserialized collector cannot register hooks")
        for name, submodule in self._model.named_modules():
            # skip the root module (empty name) and non-leaf containers so we
            # only capture the actual activation-producing layers once
            if name == "" or len(list(submodule.children())) > 0:
                continue
            handle = submodule.register_forward_hook(partial(self.hook, name))
            self._registered_hooks.append(handle)

        self._norm_params = {}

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

        module_role = get_module_role(module, module_name, self._output_embeddings)
        if module_role == ModuleRole.NORM and hasattr(module, "weight"):
            self._norm_params[module_name] = module.weight

        dim_reduction_fn = self._dim_reduction_fn
        if dim_reduction_fn is None:
            raise RuntimeError("activation dimension reduction function is not set")
        reduced = dim_reduction_fn(self._model_name, module_name, output.detach())
        flat = reduced.flatten()
        k = min(self.topk_k_to_collect, flat.numel())
        if k == 0:
            return
        topk_values = torch.topk(flat, k=k)
        coordinates = torch.unravel_index(topk_values.indices, reduced.shape)
        new_topk = [
            ActivationValue(
                value=value.item(),
                index=tuple(int(axis[position].item()) for axis in coordinates),
                module_name=module_name,
                role=module_role,
            )
            for position, value in enumerate(topk_values.values)
        ]
        self._merge_module_topk(module_name, new_topk)

    def remove_hooks(self) -> None:
        for handle in self._registered_hooks:
            handle.remove()
        self._registered_hooks.clear()

    def _merge_module_topk(
        self, module_name: str, new_topk: list[ActivationValue]
    ) -> None:
        """Set a module's values to top-k(current top-k + new top-k)."""
        idx2val: dict[tuple[int, ...], ActivationValue] = {}
        for activation in [*self.topk_per_module.get(module_name, ()), *new_topk]:
            previous = idx2val.get(activation.index)
            if previous is None or activation.value > previous.value:
                idx2val[activation.index] = activation
        self.topk_per_module[module_name] = sorted(
            idx2val.values(), key=lambda activation: activation.value, reverse=True
        )[: self.topk_k_to_collect]

    def get_topk_global(self) -> list[ActivationValue]:
        activations = (
            activation
            for module_values in self.topk_per_module.values()
            for activation in module_values
        )
        return sorted(
            activations, key=lambda activation: activation.value, reverse=True
        )[: self.topk_k_to_collect]
