"""
There are two main purposes for this file:
1. Select parameters for weight removal
2. Extract parameter info (in_transformer_block, block_index, etc.) for the further
   analysis

Shared, architecture-neutral parameter classification and filtering.

A filter first selects from the universe of supported floating-point
parameters. With `inverse=True` its result is complemented relative to that
same universe, never relative to every object in `state_dict`. An
`exclude_regex`, when provided, is applied last to the resulting selection.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Any, Literal, TypeAlias

import torch
import torch.nn as nn
from transformers import pytorch_utils

LINEAR_LIKE = (nn.Linear, pytorch_utils.Conv1D)
CONV_LIKE = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)
NORM_LIKE = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)
ConvModule: TypeAlias = (
    nn.Conv1d
    | nn.Conv2d
    | nn.Conv3d
    | nn.ConvTranspose1d
    | nn.ConvTranspose2d
    | nn.ConvTranspose3d
)

TRANSFORMER_BLOCK_RE = re.compile(
    r"(?:^|\.)(?:(?:layers|h|blocks)\.|encoder\.layer\.)"
    r"(?P<block_index>\d+)(?:\.|$)"
)
LM_HEAD_RE = re.compile(r"(?:^|\.)lm_head(?:\.|$)")


def is_in_transformer_block(module_name: str) -> bool:
    return bool(TRANSFORMER_BLOCK_RE.search(module_name))


class ModuleRole(Enum):
    """Semantic/physical labels used for activation-producing modules."""

    NORM = "norm"
    EMBEDDING = "embedding"
    HEAD = "head"
    ROUTER = "router"
    EXPERTS = "experts"
    CONV = "conv"
    LINEAR = "linear"
    OTHER = "other"


class PhysicalRole(str, Enum):
    """The physical operation that owns a parameter."""

    NORM = "norm"
    EMBEDDING = "embedding"
    CONV = "conv"
    LINEAR = "linear"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class TransformerParameterAttributes:
    in_transformer_block: bool
    block_index: int | None = None
    is_router: bool = False
    is_expert: bool = False
    kind: Literal["transformer"] = field(default="transformer", init=False)


@dataclass(frozen=True, slots=True)
class ConvNetParameterAttributes:
    in_channels: int
    out_channels: int
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    groups: int
    is_depthwise: bool
    is_pointwise: bool
    kind: Literal["convnet"] = field(default="convnet", init=False)


ParameterAttributes: TypeAlias = (
    TransformerParameterAttributes | ConvNetParameterAttributes
)


@dataclass(frozen=True, slots=True)
class ParameterInfo:
    parameter_name: str
    module_name: str
    shape: tuple[int, ...]
    physical_role: PhysicalRole
    attributes: ParameterAttributes | None = None

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    def to_serializable(self) -> dict[str, Any]:
        value = asdict(self)
        value["shape"] = list(self.shape)
        value["physical_role"] = self.physical_role.value
        return value

    @classmethod
    def from_serializable(cls, value: dict[str, Any]) -> "ParameterInfo":
        attributes_value = value.get("attributes")
        attributes: ParameterAttributes | None = None
        if attributes_value is not None:
            attributes_value = dict(attributes_value)
            kind = attributes_value.pop("kind")
            if kind == "transformer":
                attributes = TransformerParameterAttributes(**attributes_value)
            elif kind == "convnet":
                attributes_value["kernel_size"] = tuple(attributes_value["kernel_size"])
                attributes_value["stride"] = tuple(attributes_value["stride"])
                attributes = ConvNetParameterAttributes(**attributes_value)
            else:
                raise ValueError(f"unknown parameter attribute kind: {kind!r}")

        return cls(
            parameter_name=value["parameter_name"],
            module_name=value["module_name"],
            shape=tuple(value["shape"]),
            physical_role=PhysicalRole(value["physical_role"]),
            attributes=attributes,
        )


def _is_router_module(module: nn.Module) -> bool:
    return type(module).__name__.lower().endswith("router")


def _is_experts_module(module: nn.Module) -> bool:
    return type(module).__name__.lower().endswith("experts")


def _is_norm_module(module: nn.Module) -> bool:
    # Transformers has many architecture-local normalization classes. Their
    # stable common API is their class name.
    class_name = type(module).__name__.lower()
    return isinstance(module, NORM_LIKE) or class_name.endswith(
        ("layernorm", "rmsnorm")
    )


def _is_bias_leaf(leaf: str) -> bool:
    """Recognize ordinary and fused-container bias parameter names."""
    return leaf == "bias" or leaf.endswith("_bias")


def get_module_role(
    module: nn.Module,
    module_name: str = "",
    output_embeddings: nn.Module | None = None,
) -> ModuleRole:
    if _is_norm_module(module):
        return ModuleRole.NORM
    if module is output_embeddings or LM_HEAD_RE.search(module_name):
        return ModuleRole.HEAD
    if isinstance(module, nn.Embedding):
        return ModuleRole.EMBEDDING
    if _is_router_module(module):
        return ModuleRole.ROUTER
    if _is_experts_module(module):
        return ModuleRole.EXPERTS
    if isinstance(module, CONV_LIKE):
        return ModuleRole.CONV
    if isinstance(module, LINEAR_LIKE):
        return ModuleRole.LINEAR
    return ModuleRole.OTHER


def get_parameter_physical_role(
    module: nn.Module,
    parameter: torch.Tensor,
    parameter_leaf: str = "",
) -> PhysicalRole:
    if _is_norm_module(module):
        return PhysicalRole.NORM
    if isinstance(module, nn.Embedding):
        return PhysicalRole.EMBEDDING
    if isinstance(module, CONV_LIKE):
        return PhysicalRole.CONV
    # Routers and fused expert containers often own raw Parameter tensors and
    # call functional linear operations instead of containing nn.Linear modules.
    if isinstance(module, LINEAR_LIKE):
        return PhysicalRole.LINEAR
    if _is_router_module(module) and (
        parameter.ndim >= 2 or _is_bias_leaf(parameter_leaf)
    ):
        return PhysicalRole.LINEAR
    if _is_experts_module(module) and parameter.ndim >= 2:
        return PhysicalRole.LINEAR
    return PhysicalRole.OTHER


def _convnet_attributes(module: ConvModule) -> ConvNetParameterAttributes:
    kernel_size = tuple(module.kernel_size)
    return ConvNetParameterAttributes(
        in_channels=module.in_channels,
        out_channels=module.out_channels,
        kernel_size=kernel_size,
        stride=tuple(module.stride),
        groups=module.groups,
        is_depthwise=(
            module.groups == module.in_channels
            and module.out_channels % module.in_channels == 0
        ),
        is_pointwise=all(size == 1 for size in kernel_size),
    )


def get_parameter_infos(model: nn.Module) -> dict[str, ParameterInfo]:
    """Return one metadata record per canonical (deduplicated) parameter."""
    canonical = dict(model.named_parameters())
    canonical_by_id = {id(parameter): name for name, parameter in canonical.items()}
    has_transformer_blocks = any(
        is_in_transformer_block(name) for name, _ in model.named_modules()
    )
    router_parameter_ids = {
        id(parameter)
        for _, module in model.named_modules()
        if _is_router_module(module)
        for parameter in module.parameters(recurse=True)
    }
    expert_parameter_ids = {
        id(parameter)
        for _, module in model.named_modules()
        if _is_experts_module(module)
        for parameter in module.parameters(recurse=True)
    }
    result: dict[str, ParameterInfo] = {}

    for module_name, module in model.named_modules():
        match = TRANSFORMER_BLOCK_RE.search(module_name)
        for leaf, parameter in module.named_parameters(recurse=False):
            canonical_name = canonical_by_id.get(id(parameter))
            if canonical_name is None or canonical_name in result:
                continue

            role = get_parameter_physical_role(module, parameter, leaf)
            attributes: ParameterAttributes | None = None
            if has_transformer_blocks:
                attributes = TransformerParameterAttributes(
                    in_transformer_block=match is not None,
                    block_index=(int(match.group("block_index")) if match else None),
                    is_router=id(parameter) in router_parameter_ids,
                    is_expert=id(parameter) in expert_parameter_ids,
                )
            elif isinstance(module, CONV_LIKE):
                attributes = _convnet_attributes(module)

            result[canonical_name] = ParameterInfo(
                parameter_name=canonical_name,
                module_name=module_name,
                shape=tuple(parameter.shape),
                physical_role=role,
                attributes=attributes,
            )

    return result


@dataclass(frozen=True)
class ParamFilter:
    name: str
    param_regex: str | None = None
    roles: list[PhysicalRole] | None = None
    block_only: bool = False
    include_bias: bool = True
    inverse: bool = False
    exclude_regex: str | None = None

    def resolve(self, model: nn.Module) -> tuple[str, ...]:
        canonical = dict(model.named_parameters())
        canonical_by_id = {id(parameter): name for name, parameter in canonical.items()}
        base, selected, excluded = set(), set(), set()
        for module_name, module in model.named_modules():
            in_block = is_in_transformer_block(module_name)
            for leaf, parameter in module.named_parameters(recurse=False):
                full_name = f"{module_name}.{leaf}" if module_name else leaf
                canonical_name = canonical_by_id.get(id(parameter))

                if canonical_name is None or not parameter.is_floating_point():
                    continue
                if self.exclude_regex and re.search(self.exclude_regex, full_name):
                    excluded.add(canonical_name)
                if not self.include_bias and _is_bias_leaf(leaf):
                    continue

                base.add(canonical_name)
                if self.block_only and not in_block:
                    continue

                role = get_parameter_physical_role(module, parameter, leaf)
                if self.roles and role not in self.roles:
                    continue
                if self.param_regex and not re.search(self.param_regex, full_name):
                    continue
                selected.add(canonical_name)

        result = (base - selected) if self.inverse else selected
        result -= excluded
        return tuple(name for name in canonical if name in result)

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "ParamFilter":
        """Create a filter from a mapping, Namespace, or SimpleNamespace."""
        if isinstance(config, Mapping):
            values = config
        else:
            try:
                values = vars(config)
            except TypeError as error:
                raise TypeError(
                    "config must be a mapping or namespace-like object"
                ) from error

        filter_name = str(values.get("filter", "all"))
        if filter_name != "custom":
            try:
                param_filter = FILTERS[filter_name]
            except KeyError as error:
                raise ValueError(f"unknown parameter filter: {filter_name}") from error
            inverse = param_filter.inverse ^ bool(values.get("filter_inverse", False))
            configured_exclude = values.get("exclude_regex")
            if param_filter.exclude_regex and configured_exclude:
                exclude_regex = (
                    f"(?:{param_filter.exclude_regex})|(?:{configured_exclude})"
                )
            else:
                exclude_regex = param_filter.exclude_regex or configured_exclude
            return replace(
                param_filter,
                inverse=inverse,
                exclude_regex=exclude_regex,
            )

        roles_value = values.get("filter_roles", "")
        if isinstance(roles_value, str):
            role_names = (item.strip() for item in roles_value.split(","))
        else:
            role_names = roles_value
        roles = [PhysicalRole(role) for role in role_names if role]
        return cls(
            name="custom",
            param_regex=values.get("filter_regex"),
            roles=roles,
            inverse=bool(values.get("filter_inverse", False)),
            exclude_regex=values.get("exclude_regex"),
        )


# 'transformer block' filters select both model.language_model.layers.N and
# model.vision_tower.layers.N on Muse-Glimmer. If we run this model on texts
# there are no grads on model.vision_tower.layers.N, and, as a result,
# those layers are not modified. It's might be similar on other
# models loaded via AutoModelForImageTextToText
FILTERS = {
    "all": ParamFilter("all"),
    "all_linear": ParamFilter("all_linear", roles=[PhysicalRole.LINEAR]),
    "all_conv": ParamFilter("all_conv", roles=[PhysicalRole.CONV]),
    "all_norms": ParamFilter("all_norms", roles=[PhysicalRole.NORM]),
    "all_no_norms": ParamFilter(
        "all_no_norms", roles=[PhysicalRole.NORM], inverse=True
    ),
    "all_no_norms_no_sinks": ParamFilter(
        "all_no_norms_no_sinks",
        roles=[PhysicalRole.NORM],
        inverse=True,
        exclude_regex=r"(?:^|\.)sinks$",
    ),
    "transformer_block": ParamFilter("transformer_block", block_only=True),
    "transformer_block_linear": ParamFilter(
        "transformer_block_linear",
        roles=[PhysicalRole.LINEAR],
        block_only=True,
    ),
    "transformer_block_norms": ParamFilter(
        "transformer_block_norms",
        roles=[PhysicalRole.NORM],
        block_only=True,
    ),
    "mlp_down": ParamFilter(
        "mlp_down",
        param_regex=(
            r"(?:^|\.)(?:(?:mlp|feed_forward|shared_expert)\."
            r"(?:down_proj(?:\.linear)?|c_proj)\.weight|"
            r"experts(?:\.\d+)?\.down_proj(?:\.weight)?|fc2\.weight|"
            r"linear_fc2\.weight|output\.dense\.weight|"
            r"block_sparse_moe\.experts\.\d+\.w2\.weight)$"
        ),
        roles=[PhysicalRole.LINEAR],
        block_only=True,
        include_bias=False,
    ),
    "transformer_block_linear_no_bias": ParamFilter(
        "transformer_block_linear_no_bias",
        roles=[PhysicalRole.LINEAR],
        block_only=True,
        include_bias=False,
    ),
    "resnet_block_conv_no_bias": ParamFilter(
        "resnet_block_conv_no_bias",
        param_regex=r"(?:^|\.)encoder\.stages\.\d+\.layers\.\d+(?:\.|$)",
        roles=[PhysicalRole.CONV],
        include_bias=False,
    ),
    "linear_conv_no_bias": ParamFilter(
        "linear_conv_no_bias",
        roles=[PhysicalRole.LINEAR, PhysicalRole.CONV],
        include_bias=False,
    ),
}
