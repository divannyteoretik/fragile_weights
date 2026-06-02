"""Layer-probe pipeline for capturing activations, inputs, and weights from
any decoder LM, and selectively modifying weights.

Design (see chat history for the discussion that arrived at it):

  * **One `Probe` per hookable module.** Probes are keyed by their full module
    path (e.g. `model.layers.0.mlp.down_proj`), the same string `state_dict`
    uses for that module's parameters. No per-fusion-sublayer probes; no
    cached `block_idx`/`layer_type`/`expert_idx` on the probe itself.

  * **One `LayerView` per logical layer**, produced at *selection* time.
    `LayerView` is a pure data record: it carries a pre-computed live view
    of `weight` / `bias` (a `tensor.narrow(...)` / fancy-indexing view that
    tracks mutations through the underlying `nn.Parameter`), plus the
    geometry needed to translate in-view indices to full-parameter indices
    (`out_slice_start`, `out_stride`, `out_offset`, `expert_param_idx`).
    Activations and inputs are looked up lazily from `probe.captured`
    (because the captured tensors change per forward pass) via a small
    `path + slice` descriptor.

  * **`LayerKind`** owns the architecture knowledge: a regex that matches
    module paths, plus two callables — `install_hook` and `extract_views`.
    The default kind handles every standard layer; gpt-oss experts have a
    bespoke kind that monkey-patches `forward` to capture per-expert
    intermediates and emits multiple `LayerView`s from a single `Probe`.

  * **Selection** is a pure filter over `LayerView`s:
    `select(probes, layer_types=..., block_idxs=..., expert_idxs=...,
    name_regex=...)`. The selector calls `kind.extract_views(probe)` once
    per probe and filters the results.

This file is intentionally standalone and not bit-for-bit equivalent with
`massive_weights.py`. It reuses `LALayerType` and `NORM_CLASSES` from there
to stay in sync about which modules count as norms / which canonical layer
type names exist; everything else is fresh.

Public surface:

    Probe                            # one per hookable module
    LayerView                        # one per logical layer (at selection time)
    LayerKind                        # arch-rule (regex + hook + extractor)
    LargeActivation                  # a (view, idx, value) record
    WeightEdit                       # a (view, type, full_idx, value) record
    discover_probes(model, scope=..., include_generic=...) -> dict[str, Probe]
    capture(probes, model, inputs)   -> populates probe.captured
    select(probes, ...)              -> list[LayerView]
    largest_activations(views, ...)  -> list[LargeActivation]
    get_weights_by_influence(la, ...) -> list[WeightEdit]
    apply_edits(edits, fn)           -> mutates model in-place
    remove_edits(edits, model_type)  -> convenience: zero-out (or -1 for gemma norms)
    simple_layer_selection(...)      -> list[LayerView]
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal

import torch
import torch.nn as nn
from transformers import pytorch_utils

from massive_weights import LALayerType, NORM_CLASSES


# =============================================================================
# Axis info — output axis of a 2-D weight, and the "1-D norm weight" flag.
# =============================================================================


@dataclass(frozen=True)
class AxisInfo:
    out_axis: int
    in_axis: int
    is_one_dim: bool = False


def _axes_for(module: nn.Module) -> AxisInfo:
    if isinstance(module, nn.Linear):
        return AxisInfo(out_axis=0, in_axis=1)
    if isinstance(module, pytorch_utils.Conv1D):
        return AxisInfo(out_axis=1, in_axis=0)
    if isinstance(module, NORM_CLASSES):
        return AxisInfo(out_axis=0, in_axis=0, is_one_dim=True)
    raise ValueError(f"_axes_for: unsupported module {type(module).__name__}")


def _is_standard_hookable(module: nn.Module) -> bool:
    return isinstance(module, (nn.Linear, pytorch_utils.Conv1D)) or isinstance(
        module, NORM_CLASSES
    )


# Sentinel for "no last-axis slicing" on activation / input lookups. Reused so
# `view.activation_slice is _FULL_SLICE` is a cheap identity check.
_FULL_SLICE = slice(None)


# =============================================================================
# Probe and LayerView dataclasses.
# =============================================================================


@dataclass
class Probe:
    """One hook target. Lives for the lifetime of the model.

    `captured` is filled by `capture(...)` according to the kind's `install_hook`.
    Standard kinds populate `captured["input"]` and `captured["output"]`;
    custom kinds (gpt-oss) populate richer structures the corresponding
    `extract_views` knows how to consume.
    """

    full_name: str          # full module path, e.g. "model.layers.0.mlp.down_proj"
    block_idx: int | None   # transformer block index when inside a block; else None
    module: nn.Module
    kind: "LayerKind"
    model_type: str = ""

    captured: dict[str, Any] = field(default_factory=dict, repr=False)

    def __repr__(self) -> str:
        return (
            f"Probe({self.full_name}, block={self.block_idx}, "
            f"kind={self.kind.label}, captured={list(self.captured)})"
        )


@dataclass
class LayerView:
    """One logical layer.

    Reads are direct: `view.weight` / `view.bias` are pre-computed tensor views
    (mutations to the underlying `nn.Parameter` propagate through them).
    `view.activations` / `view.inputs` are lazy properties because the
    captured tensors are overwritten per forward pass.

    Writes go through `weight_param` / `bias_param` (the underlying
    parameters) and use `out_slice_start` / `out_stride` / `out_offset` /
    `expert_param_idx` to translate in-view indices to full-parameter indices.
    See `full_weight_idx` / `full_bias_idx`.
    """

    probe: Probe
    layer_type: LALayerType
    name: str                       # globally unique selection / serialization key
    block_idx: int | None
    expert_idx: int | None
    is_one_dim: bool
    axes: AxisInfo

    # Pre-computed live views (track mutations to the underlying parameter).
    weight: torch.Tensor
    bias: torch.Tensor | None

    # Underlying parameters that writes go through.
    weight_param: torch.Tensor
    bias_param: torch.Tensor | None

    # Geometry for translating (j_in_view, k) to a full-parameter index.
    # Default values cover the "non-fused standard layer" case; fused and
    # gpt-oss views override.
    out_slice_start: int = 0
    out_stride: int = 1
    out_offset: int = 0
    expert_param_idx: int | None = None  # gpt-oss: prepended to the write index

    # Activation / input lookup: a path into `probe.captured`, plus an
    # optional slice along the last axis. `_FULL_SLICE` means no narrowing.
    activation_path: tuple = ("output",)
    activation_slice: slice = _FULL_SLICE
    input_path: tuple = ("input",)
    input_slice: slice = _FULL_SLICE

    @property
    def activations(self) -> torch.Tensor | None:
        return _lookup_captured(self.probe.captured, self.activation_path, self.activation_slice)

    @property
    def inputs(self) -> torch.Tensor | None:
        return _lookup_captured(self.probe.captured, self.input_path, self.input_slice)

    @property
    def has_bias(self) -> bool:
        return self.bias is not None

    def write_weight(self, in_view_idx: Any, value: Any) -> None:
        """Convenience: translate an in-view index and write through to the
        underlying parameter."""
        if self.is_one_dim:
            j = int(in_view_idx[0] if isinstance(in_view_idx, tuple) else in_view_idx)
            idx: Any = full_weight_idx(self, j, 0)
        else:
            j, k = in_view_idx
            idx = full_weight_idx(self, int(j), int(k))
        with torch.no_grad():
            self.weight_param.data[idx] = value

    def write_bias(self, in_view_idx: int, value: Any) -> None:
        if self.bias_param is None:
            raise ValueError(f"view {self.name} has no bias")
        idx = full_bias_idx(self, int(in_view_idx))
        with torch.no_grad():
            self.bias_param.data[idx] = value

    def __repr__(self) -> str:
        ty = self.layer_type.name if isinstance(self.layer_type, LALayerType) else str(self.layer_type)
        return f"LayerView({self.name}, type={ty}, expert={self.expert_idx})"


def _lookup_captured(captured: dict[str, Any], path: tuple, sl: slice) -> torch.Tensor | None:
    d: Any = captured
    for key in path:
        if isinstance(d, dict):
            d = d.get(key)
            if d is None:
                return None
        else:
            return None
    if not isinstance(d, torch.Tensor):
        return None
    return d if sl is _FULL_SLICE else d[..., sl]


# =============================================================================
# Index translation: in-view (j, k) -> full index into `weight_param` /
# `bias_param`. One function, dispatches on view fields.
# =============================================================================


def full_weight_idx(view: LayerView, j_in_view: int, k: int) -> tuple | int:
    if view.is_one_dim:
        return int(j_in_view) + view.out_slice_start
    j_full = view.out_slice_start + view.out_offset + view.out_stride * int(j_in_view)
    if view.expert_param_idx is not None:
        return (view.expert_param_idx, int(k), j_full)
    if view.axes.out_axis == 1:  # Conv1D layout: (in, out)
        return (int(k), j_full)
    return (j_full, int(k))      # Linear layout: (out, in)


def full_bias_idx(view: LayerView, j_in_view: int) -> tuple | int:
    j_full = view.out_slice_start + view.out_offset + view.out_stride * int(j_in_view)
    if view.expert_param_idx is not None:
        return (view.expert_param_idx, j_full)
    return j_full


# =============================================================================
# LayerKind — the (regex, install_hook, extract_views) triple.
# =============================================================================


@dataclass
class LayerKind:
    label: str                                                # for repr / debugging
    name_regex: re.Pattern[str]
    types: tuple[LALayerType, ...]                            # in fusion order over out axis (empty for custom)
    install_hook: Callable[[Probe], Callable[[], None]]       # returns a cleanup callable
    extract_views: Callable[[Probe], list[LayerView]]

    def matches(self, name: str) -> bool:
        return self.name_regex.search(name) is not None


# -----------------------------------------------------------------------------
# Default install_hook: a single forward hook storing input + output.
# -----------------------------------------------------------------------------


def _default_install_hook(probe: Probe) -> Callable[[], None]:
    module = probe.module

    def hook(_mod: nn.Module, inp: Any, out: Any) -> None:
        in_ = inp[0] if isinstance(inp, tuple) else inp
        # Some modules (e.g. attention) return a tuple of tensors. Take the first.
        out_ = out[0] if isinstance(out, tuple) else out
        probe.captured["input"] = in_.detach() if isinstance(in_, torch.Tensor) else in_
        probe.captured["output"] = out_.detach() if isinstance(out_, torch.Tensor) else out_

    handle = module.register_forward_hook(hook)
    return handle.remove


# -----------------------------------------------------------------------------
# Default extract_views: one view per fusion slice (over the output axis).
# Handles standalone Linear/Conv1D/Norm AND equal-axis fusion (qkv_proj,
# c_attn, gate_up_proj).
# -----------------------------------------------------------------------------


def _default_extract_views(probe: Probe) -> list[LayerView]:
    module = probe.module
    axes = _axes_for(module)
    n_sub = len(probe.kind.types)
    bias = getattr(module, "bias", None)

    if axes.is_one_dim:
        if n_sub != 1:
            raise ValueError(f"fused norm not supported: {probe.full_name}")
        return [
            LayerView(
                probe=probe,
                layer_type=probe.kind.types[0],
                name=probe.full_name,
                block_idx=probe.block_idx,
                expert_idx=None,
                is_one_dim=True,
                axes=axes,
                weight=module.weight,
                bias=bias,
                weight_param=module.weight,
                bias_param=bias,
            )
        ]

    full_out = int(module.weight.shape[axes.out_axis])
    if full_out % n_sub != 0:
        raise ValueError(
            f"fused layer {probe.full_name}: output dim {full_out} not divisible by {n_sub}"
        )
    stride = full_out // n_sub

    views: list[LayerView] = []
    for i, layer_type in enumerate(probe.kind.types):
        start = i * stride
        weight_view = module.weight.narrow(axes.out_axis, start, stride)
        bias_view = bias.narrow(0, start, stride) if bias is not None else None
        name = probe.full_name if n_sub == 1 else f"{probe.full_name}#{layer_type.name}"
        views.append(
            LayerView(
                probe=probe,
                layer_type=layer_type,
                name=name,
                block_idx=probe.block_idx,
                expert_idx=None,
                is_one_dim=False,
                axes=axes,
                weight=weight_view,
                bias=bias_view,
                weight_param=module.weight,
                bias_param=bias,
                out_slice_start=start,
                activation_slice=slice(start, start + stride) if n_sub > 1 else _FULL_SLICE,
            )
        )
    return views


# =============================================================================
# gpt-oss MoE experts kind.
#
# `GptOssExperts` (HF) computes all experts inside one `forward(hidden_states,
# router_indices, routing_weights)`. The per-expert intermediates (input,
# gate_up, gated_output, output) are not exposed as child modules, so we
# monkey-patch `forward` to also store them on `probe.captured`.
#
# Geometry per (expert that fired) × (projection kind):
#
#   GATE: weight = gate_up_proj[e, :, 0::2]  (slice 0, stride 2)
#         bias   = gate_up_proj_bias[e, 0::2]
#         act    = per_expert[e]["gate_up"][..., 0::2]
#         in     = per_expert[e]["input"]
#   UP:   weight = gate_up_proj[e, :, 1::2]  (slice 1, stride 2)
#         bias   = gate_up_proj_bias[e, 1::2]
#         act    = per_expert[e]["gate_up"][..., 1::2]
#         in     = per_expert[e]["input"]
#   DOWN: weight = down_proj[e]              (no slicing)
#         bias   = down_proj_bias[e]
#         act    = per_expert[e]["output"]
#         in     = per_expert[e]["gated_output"]
#
# Note: not every expert fires on every forward pass; views are only emitted
# for experts that were hit. Treated as Conv1D-like (out_axis=1) because the
# layout is [n_experts, in, out].
# =============================================================================


def _gpt_oss_experts_capture_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    router_indices: torch.Tensor | None = None,
    routing_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in replacement for `GptOssExperts.forward` that *also* records
    per-expert intermediates onto `self._lp_capture`. The numerical result is
    identical to the original forward."""
    next_states = torch.zeros_like(hidden_states, dtype=hidden_states.dtype, device=hidden_states.device)
    capture: dict[str, Any] = {"input": hidden_states.detach(), "per_expert": {}}
    self._lp_capture = capture

    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(router_indices, num_classes=self.num_experts)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx_t in expert_hit:
        eidx = int(expert_idx_t[0])
        if eidx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[eidx])
        current_state = hidden_states[token_idx]
        gate_up = current_state @ self.gate_up_proj[eidx] + self.gate_up_proj_bias[eidx]
        gated_output = self._apply_gate(gate_up)
        out = gated_output @ self.down_proj[eidx] + self.down_proj_bias[eidx]
        capture["per_expert"][eidx] = {
            "input": current_state.detach(),
            "gate_up": gate_up.detach(),
            "gated_output": gated_output.detach(),
            "output": out.detach(),
            "token_idx": token_idx.detach(),
        }
        weighted_output = out * routing_weights[token_idx, top_k_pos, None]
        next_states.index_add_(0, token_idx, weighted_output.to(hidden_states.dtype))

    return next_states


def _install_hook_gpt_oss_experts(probe: Probe) -> Callable[[], None]:
    module = probe.module
    original_forward = module.forward

    def patched_forward(*args: Any, **kwargs: Any) -> Any:
        out = _gpt_oss_experts_capture_forward(module, *args, **kwargs)
        probe.captured.update(module._lp_capture)  # type: ignore[attr-defined]
        return out

    module.forward = patched_forward  # type: ignore[assignment]

    def restore() -> None:
        module.forward = original_forward  # type: ignore[assignment]
        if hasattr(module, "_lp_capture"):
            del module._lp_capture

    return restore


# Conv1D-like axes for gpt-oss param layout `[n_experts, in, out]`.
_GPT_OSS_AXES = AxisInfo(out_axis=1, in_axis=0)


def _gpt_oss_make_expert_views(probe: Probe) -> list[LayerView]:
    module = probe.module
    per_expert: dict[int, dict[str, Any]] = probe.captured.get("per_expert", {})
    views: list[LayerView] = []

    for eidx in per_expert:
        views.append(
            LayerView(
                probe=probe,
                layer_type=LALayerType.MLP_GATE,
                name=f"{probe.full_name}#expert_{eidx}.gate",
                block_idx=probe.block_idx,
                expert_idx=eidx,
                is_one_dim=False,
                axes=_GPT_OSS_AXES,
                weight=module.gate_up_proj[eidx, :, 0::2],
                bias=module.gate_up_proj_bias[eidx, 0::2],
                weight_param=module.gate_up_proj,
                bias_param=module.gate_up_proj_bias,
                out_stride=2,
                out_offset=0,
                expert_param_idx=eidx,
                activation_path=("per_expert", eidx, "gate_up"),
                activation_slice=slice(0, None, 2),
                input_path=("per_expert", eidx, "input"),
            )
        )
        views.append(
            LayerView(
                probe=probe,
                layer_type=LALayerType.MLP_UP,
                name=f"{probe.full_name}#expert_{eidx}.up",
                block_idx=probe.block_idx,
                expert_idx=eidx,
                is_one_dim=False,
                axes=_GPT_OSS_AXES,
                weight=module.gate_up_proj[eidx, :, 1::2],
                bias=module.gate_up_proj_bias[eidx, 1::2],
                weight_param=module.gate_up_proj,
                bias_param=module.gate_up_proj_bias,
                out_stride=2,
                out_offset=1,
                expert_param_idx=eidx,
                activation_path=("per_expert", eidx, "gate_up"),
                activation_slice=slice(1, None, 2),
                input_path=("per_expert", eidx, "input"),
            )
        )
        views.append(
            LayerView(
                probe=probe,
                layer_type=LALayerType.MLP_DOWN,
                name=f"{probe.full_name}#expert_{eidx}.down",
                block_idx=probe.block_idx,
                expert_idx=eidx,
                is_one_dim=False,
                axes=_GPT_OSS_AXES,
                weight=module.down_proj[eidx],
                bias=module.down_proj_bias[eidx],
                weight_param=module.down_proj,
                bias_param=module.down_proj_bias,
                expert_param_idx=eidx,
                activation_path=("per_expert", eidx, "output"),
                input_path=("per_expert", eidx, "gated_output"),
            )
        )

    return views


# -----------------------------------------------------------------------------
# gpt-oss router kind. The router is a small nn.Module (NOT nn.Linear) with a
# `weight` of shape [n_experts, hidden] and `bias` of shape [n_experts]. Treat
# it like a Linear: out_axis=0, no fusion. Returns a 3-tuple from `forward`;
# the default hook stores the first element (router_logits) as "output".
# -----------------------------------------------------------------------------


def _gpt_oss_router_extract_views(probe: Probe) -> list[LayerView]:
    module = probe.module
    axes = AxisInfo(out_axis=0, in_axis=1)
    return [
        LayerView(
            probe=probe,
            layer_type=LALayerType.MOE_GATE,
            name=probe.full_name,
            block_idx=probe.block_idx,
            expert_idx=None,
            is_one_dim=False,
            axes=axes,
            weight=module.weight,
            bias=module.bias,
            weight_param=module.weight,
            bias_param=module.bias,
        )
    ]


# =============================================================================
# KINDS — the regex table that drives discovery. First match wins; the gpt-oss
# entries appear before generic ones because their containers don't satisfy
# `_is_standard_hookable` and need bespoke logic.
# =============================================================================


def _kind(label, regex, types, hook=_default_install_hook, extract=_default_extract_views):
    return LayerKind(
        label=label,
        name_regex=re.compile(regex),
        types=tuple(types),
        install_hook=hook,
        extract_views=extract,
    )


KINDS: list[LayerKind] = [
    # gpt-oss (must come before catch-alls).
    _kind(
        "gpt_oss_experts",
        r"(?:^|\.)mlp\.experts$",
        types=(LALayerType.MLP_GATE, LALayerType.MLP_UP, LALayerType.MLP_DOWN),
        hook=_install_hook_gpt_oss_experts,
        extract=_gpt_oss_make_expert_views,
    ),
    _kind(
        "gpt_oss_router",
        r"(?:^|\.)mlp\.router$",
        types=(LALayerType.MOE_GATE,),
        hook=_default_install_hook,
        extract=_gpt_oss_router_extract_views,
    ),

    # gpt2
    _kind("gpt2_c_attn", r"(?:^|\.)attn\.c_attn$",
          (LALayerType.ATTN_Q, LALayerType.ATTN_K, LALayerType.ATTN_V)),
    _kind("gpt2_attn_out", r"(?:^|\.)attn\.c_proj$", (LALayerType.ATTN_OUT,)),
    _kind("gpt2_mlp_up", r"(?:^|\.)mlp\.c_fc$", (LALayerType.MLP_UP,)),
    _kind("gpt2_mlp_down", r"(?:^|\.)mlp\.c_proj$", (LALayerType.MLP_DOWN,)),
    _kind("gpt2_input_norm", r"(?:^|\.)ln_1$", (LALayerType.INPUT_NORM,)),
    _kind("gpt2_post_attn_norm", r"(?:^|\.)ln_2$", (LALayerType.POST_ATTN_NORM,)),

    # llama family (smollm2/3, mistral, olmo, qwen3, gemma, gemma2, gemma3_text)
    _kind("attn_q", r"(?:^|\.)self_attn\.q_proj$", (LALayerType.ATTN_Q,)),
    _kind("attn_k", r"(?:^|\.)self_attn\.k_proj$", (LALayerType.ATTN_K,)),
    _kind("attn_v", r"(?:^|\.)self_attn\.v_proj$", (LALayerType.ATTN_V,)),
    _kind("attn_out", r"(?:^|\.)self_attn\.o_proj$", (LALayerType.ATTN_OUT,)),
    _kind("attn_q_norm", r"(?:^|\.)self_attn\.q_norm$", (LALayerType.Q_NORM,)),
    _kind("attn_k_norm", r"(?:^|\.)self_attn\.k_norm$", (LALayerType.K_NORM,)),
    _kind("input_norm", r"(?:^|\.)input_layernorm$", (LALayerType.INPUT_NORM,)),
    _kind("post_attn_norm", r"(?:^|\.)post_attention_layernorm$", (LALayerType.POST_ATTN_NORM,)),
    _kind("pre_ff_norm", r"(?:^|\.)pre_feedforward_layernorm$", (LALayerType.PRE_FEEDFORWARD_NORM,)),
    _kind("post_ff_norm", r"(?:^|\.)post_feedforward_layernorm$", (LALayerType.POST_FEEDFORWARD_NORM,)),
    _kind("mlp_up", r"(?:^|\.)mlp\.up_proj$", (LALayerType.MLP_UP,)),
    _kind("mlp_gate", r"(?:^|\.)mlp\.gate_proj$", (LALayerType.MLP_GATE,)),
    _kind("mlp_down", r"(?:^|\.)mlp\.down_proj$", (LALayerType.MLP_DOWN,)),

    # phi3 fused
    _kind("phi3_qkv", r"(?:^|\.)self_attn\.qkv_proj$",
          (LALayerType.ATTN_Q, LALayerType.ATTN_K, LALayerType.ATTN_V)),
    # NOTE: fusion order matches REVERSE_LAYER_MAP['phi3'] (UP first, then GATE).
    _kind("phi3_gate_up", r"(?:^|\.)mlp\.gate_up_proj$",
          (LALayerType.MLP_UP, LALayerType.MLP_GATE)),

    # opt
    _kind("opt_attn_out", r"(?:^|\.)self_attn\.out_proj$", (LALayerType.ATTN_OUT,)),
    _kind("opt_attn_norm", r"(?:^|\.)self_attn_layer_norm$", (LALayerType.POST_ATTN_NORM,)),
    _kind("opt_final_norm", r"(?:^|\.)final_layer_norm$", (LALayerType.POST_FEEDFORWARD_NORM,)),
    _kind("opt_fc1", r"(?:^|\.)fc1$", (LALayerType.MLP_UP,)),
    _kind("opt_fc2", r"(?:^|\.)fc2$", (LALayerType.MLP_DOWN,)),

    # mixtral / qwen3-moe top-level gate (NOT the per-expert nn.Linears below)
    _kind("moe_gate", r"(?:^|\.)block_sparse_moe\.gate$", (LALayerType.MOE_GATE,)),

    # mixtral / qwen3-moe per-expert leaves
    _kind("moe_expert_w1", r"\.experts\.\d+\.w1$", (LALayerType.MLP_UP,)),
    _kind("moe_expert_w2", r"\.experts\.\d+\.w2$", (LALayerType.MLP_DOWN,)),
    _kind("moe_expert_w3", r"\.experts\.\d+\.w3$", (LALayerType.MLP_GATE,)),

    # Root-level transformer modules (outside block loops).
    _kind("embed", r"(?:^|\.)embed_tokens$", (LALayerType.EMBED,)),
    _kind("wte", r"(?:^|\.)wte$", (LALayerType.EMBED,)),
    _kind("wpe", r"(?:^|\.)wpe$", (LALayerType.EMBED,)),
    _kind("word_embeddings", r"(?:^|\.)word_embeddings$", (LALayerType.EMBED,)),
    _kind("lm_head", r"(?:^|\.)lm_head$", (LALayerType.LM_HEAD,)),
    _kind("model_norm", r"(?:^|\.)model\.norm$", (LALayerType.POST_FEEDFORWARD_NORM,)),
    _kind("ln_f", r"(?:^|\.)ln_f$", (LALayerType.POST_FEEDFORWARD_NORM,)),
    _kind("root_norm", r"(?:^|\.)norm$", (LALayerType.POST_FEEDFORWARD_NORM,)),
]

# Fallback kinds for unmatched hookable modules (not listed in KINDS — matched
# only via `_generic_kind_for`, never through `_kind_for`).
_GENERIC_LINEAR_KIND = LayerKind(
    label="generic_linear",
    name_regex=re.compile(r"$^"),
    types=(LALayerType.GENERIC_LINEAR,),
    install_hook=_default_install_hook,
    extract_views=_default_extract_views,
)
_GENERIC_NORM_KIND = LayerKind(
    label="generic_norm",
    name_regex=re.compile(r"$^"),
    types=(LALayerType.GENERIC_NORM,),
    install_hook=_default_install_hook,
    extract_views=_default_extract_views,
)


_MIXTRAL_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")

# Root-level modules included when scope="blocks_and_root".
_ROOT_SCOPE_RE = re.compile(
    r"(?:^|\.)("
    r"embed_tokens|"
    r"wte|"
    r"wpe|"
    r"word_embeddings|"
    r"lm_head|"
    r"model\.norm|"
    r"ln_f|"
    r"norm|"
    r"decoder\.final_layer_norm"
    r")$"
)


def _kind_for(name: str) -> LayerKind | None:
    """Return the first KIND whose regex matches `name`, or None for unmapped
    modules. Add an entry to `KINDS` to extend the pipeline to a new
    architecture."""
    for kind in KINDS:
        if kind.matches(name):
            return kind
    return None


def _generic_kind_for(module: nn.Module) -> LayerKind | None:
    if isinstance(module, (nn.Linear, pytorch_utils.Conv1D)):
        return _GENERIC_LINEAR_KIND
    if isinstance(module, NORM_CLASSES):
        return _GENERIC_NORM_KIND
    return None


def _extract_block_idx(path: str, layers_prefix: str) -> int | None:
    if not layers_prefix or f"{layers_prefix}." not in path:
        return None
    rest = path.split(f"{layers_prefix}.", 1)[1]
    head, _, _ = rest.partition(".")
    return int(head) if head.isdigit() else None


def _path_in_block(path: str, layers_prefix: str) -> bool:
    return bool(layers_prefix) and path.startswith(f"{layers_prefix}.")


def _in_discovery_scope(
    path: str,
    scope: Literal["blocks", "blocks_and_root", "all"],
    layers_prefix: str,
    kind: LayerKind | None,
) -> bool:
    if scope == "all":
        return True
    in_block = _path_in_block(path, layers_prefix)
    if scope == "blocks":
        return in_block
    if in_block:
        return True
    if _ROOT_SCOPE_RE.search(path) is not None:
        return True
    # Architecture-specific layer outside blocks (e.g. OPT decoder.final_layer_norm).
    return (
        kind is not None
        and kind.label not in ("generic_linear", "generic_norm")
    )


# =============================================================================
# Block / expert idx extraction. Block index is parsed from paths under the
# layers prefix returned by `_find_blocks`. Expert index comes from the path
# (mixtral pattern); gpt-oss expert_idx is per-view and not derivable from
# the probe path.
# =============================================================================


def _find_blocks(model: nn.Module) -> tuple[str, nn.Module]:
    """Return ``(layers_prefix, layers)`` where block *i* is named
    ``{layers_prefix}.{i}.…`` in ``named_modules()``."""
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return "transformer.h", model.transformer.h  # gpt2
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return "model.layers", model.model.layers
    if (hasattr(model, "model") and hasattr(model.model, "decoder")
            and hasattr(model.model.decoder, "layers")):
        return "model.decoder.layers", model.model.decoder.layers
    raise ValueError(
        "could not find transformer blocks; extend `_find_blocks` for this architecture"
    )


def _mixtral_expert_idx(name: str) -> int | None:
    m = _MIXTRAL_EXPERT_RE.search(name)
    return int(m.group(1)) if m else None


# =============================================================================
# Probe discovery.
# =============================================================================


def _is_gpt_oss_experts(name: str) -> bool:
    return name.endswith(".mlp.experts") or name == "mlp.experts"


def discover_probes(
    model: nn.Module,
    *,
    scope: Literal["blocks", "blocks_and_root", "all"] = "blocks",
    include_generic: bool = False,
) -> dict[str, Probe]:
    """Discover hookable modules and build one `Probe` per target.

    `scope`:
      * ``blocks`` (default) — only modules under transformer blocks (legacy).
      * ``blocks_and_root`` — blocks plus embed / lm_head / final norm, etc.
      * ``all`` — every hookable module in the model tree.

    With ``include_generic=True``, unmatched ``nn.Linear`` / ``Conv1D`` / norm
    modules get a generic kind instead of being skipped.
    """
    model_type = str(getattr(model.config, "model_type", "")) if hasattr(model, "config") else ""
    try:
        layers_prefix, _ = _find_blocks(model)
    except ValueError:
        layers_prefix = ""
    probes: dict[str, Probe] = {}

    for full_name, mod in model.named_modules():
        if not full_name:
            continue

        kind = _kind_for(full_name)

        if _is_gpt_oss_experts(full_name):
            if kind is None:
                continue
        elif kind is not None:
            pass
        elif _is_standard_hookable(mod):
            if not include_generic:
                continue
            kind = _generic_kind_for(mod)
            if kind is None:
                continue
        else:
            continue

        if not _in_discovery_scope(full_name, scope, layers_prefix, kind):
            continue

        probes[full_name] = Probe(
            full_name=full_name,
            block_idx=_extract_block_idx(full_name, layers_prefix),
            module=mod,
            kind=kind,
            model_type=model_type,
        )

    return probes


# =============================================================================
# Forward-pass capture.
# =============================================================================


def capture(
    probes: dict[str, Probe] | Iterable[Probe],
    model: nn.Module,
    model_inputs: dict[str, Any],
) -> None:
    """Install each probe's hook, run one forward pass, then remove hooks.
    After the call, `probe.captured` is populated according to the probe's
    kind."""
    probe_list = list(probes.values()) if isinstance(probes, dict) else list(probes)

    cleanups: list[Callable[[], None]] = []
    try:
        for p in probe_list:
            p.captured.clear()
            cleanups.append(p.kind.install_hook(p))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(**model_inputs)
        finally:
            if was_training:
                model.train()
    finally:
        for c in cleanups:
            c()


# =============================================================================
# Selection: filter LayerViews by layer type / block / expert / name regex.
# =============================================================================


def _to_int_set(x: Any) -> set[int] | None:
    if x is None:
        return None
    if isinstance(x, int):
        return {x}
    return {int(i) for i in x}


def select(
    probes: dict[str, Probe] | Iterable[Probe],
    *,
    layer_types: LALayerType | None = None,
    block_idxs: int | Iterable[int] | None = None,
    expert_idxs: int | Iterable[int] | None = None,
    name_regex: str | re.Pattern[str] | None = None,
    path_prefix: str | None = None,
    include_non_block: bool = False,
) -> list[LayerView]:
    """Materialize and filter LayerViews. All filters are conjunctive; pass
    `None` for any you don't care about.

    When ``block_idxs`` is set, views with ``block_idx is None`` are excluded
    unless ``include_non_block=True``.
    """
    probe_list = list(probes.values()) if isinstance(probes, dict) else list(probes)
    block_set = _to_int_set(block_idxs)
    expert_set = _to_int_set(expert_idxs)
    pat = re.compile(name_regex) if isinstance(name_regex, str) else name_regex

    out: list[LayerView] = []
    for p in probe_list:
        for view in p.kind.extract_views(p):
            if layer_types is not None and not (view.layer_type & layer_types):
                continue
            if block_set is not None:
                if view.block_idx is None:
                    if not include_non_block:
                        continue
                elif view.block_idx not in block_set:
                    continue
            if expert_set is not None:
                eidx = view.expert_idx if view.expert_idx is not None else _mixtral_expert_idx(view.name)
                if eidx not in expert_set:
                    continue
            if pat is not None and not pat.search(view.name):
                continue
            if path_prefix is not None and not view.name.startswith(path_prefix):
                continue
            out.append(view)
    return out


# =============================================================================
# Large activations.
# =============================================================================


def _token_dim_for(model_type: str, ndim: int) -> int:
    """[B, T, H] → 1; [B, n_heads, T, head_dim] → -2; [N, H] → 0."""
    assert ndim >= 2
    if ndim == 2:
        return 0
    # WHY, google? All other gemma models follow the standard logic
    return -2 if model_type == "gemma3_text" else 1


@dataclass
class LargeActivation:
    view: LayerView
    idx: tuple[int, ...]
    value: float
    token_dim: int | None = None

    @property
    def name(self) -> str:
        return self.view.name

    @property
    def layer_type(self) -> LALayerType:
        return self.view.layer_type

    @property
    def block_idx(self) -> int | None:
        return self.view.block_idx

    @property
    def expert_idx(self) -> int | None:
        return self.view.expert_idx

    @property
    def is_one_dim(self) -> bool:
        return self.view.is_one_dim


def _la_row_at(view: LayerView, j: int) -> torch.Tensor:
    """For a 2-D layer view, the row/column of `view.weight` corresponding to
    output channel `j` (inside the view's slice). Linear-style (out, in) →
    row; Conv1D-style (in, out) → column."""
    w = view.weight
    if view.axes.out_axis == 0:
        return w[j, :]
    return w[:, j]


def _filter_repeating(las: list[LargeActivation]) -> list[LargeActivation]:
    """Drop LAs whose (layer_type, block_idx, expert_idx, idx-with-token-dim-removed)
    tuple was already emitted earlier in the list."""
    seen: set[tuple[Any, ...]] = set()
    out: list[LargeActivation] = []
    for la in las:
        td = la.token_dim
        idx_t = tuple(la.idx)
        if td is None:
            idx_no_token = idx_t
        else:
            idx_no_token = tuple(idx_t[:td]) + tuple(idx_t[td + 1:])
        key = (la.layer_type, la.block_idx, la.expert_idx, idx_no_token)
        if key in seen:
            continue
        seen.add(key)
        out.append(la)
    return out


def largest_activations(
    views: list[LayerView],
    n_topk: int,
    *,
    maxtoken_only: bool = False,
    max_tokens_to_check: int = 102,
) -> list[LargeActivation]:
    """Top-`n_topk` LAs across `views`. Per-view top-K → concat → sort by
    abs(value) → take[:n_topk] → dedup."""
    candidates: list[LargeActivation] = []
    for view in views:
        act = view.activations
        if act is None:
            continue
        act = act.contiguous()

        token_dim = _token_dim_for(view.probe.model_type, act.ndim)
        if maxtoken_only:
            try:
                from util import get_maxtoken_data
                act = get_maxtoken_data(act, token_dim=token_dim)
            except ImportError:
                pass

        n_tokens = act.shape[token_dim]
        if n_tokens > max_tokens_to_check:
            raise ValueError(
                f"n_tokens ({n_tokens}) > max_tokens_to_check ({max_tokens_to_check}) "
                f"on view {view.name}"
            )

        out_abs = act.flatten().abs()
        k_to_get = min(n_topk * n_tokens, out_abs.numel())
        top = torch.topk(out_abs, k=k_to_get)
        idxs = torch.stack(torch.unravel_index(top.indices, act.shape), dim=1)
        for idx_row in idxs:
            idx_t = tuple(int(x) for x in idx_row.tolist())
            value = float(act[idx_t])
            candidates.append(LargeActivation(view=view, idx=idx_t, value=value, token_dim=token_dim))

    candidates.sort(key=lambda la: abs(la.value), reverse=True)
    candidates = candidates[:n_topk]
    return _filter_repeating(candidates)


# =============================================================================
# Influence-based weight selection + mutation.
# =============================================================================


@dataclass
class WeightEdit:
    view: LayerView
    type: str                                     # 'weight' or 'bias'
    full_idx: tuple | int                         # full index into target param (pre-translated)
    activation_idx: tuple[int, ...]
    activation_value: float
    weight_value: torch.Tensor
    influence: float | None = None

    @property
    def name(self) -> str:
        return self.view.name


def get_weights_by_influence(la: LargeActivation, get_biases: bool = True) -> list[WeightEdit]:
    """Return the weight (and optionally bias) entries that, if zeroed, would
    most reduce `la.value`. For norm layers (`is_one_dim=True`), there's a
    single weight channel + a single bias — both returned. For 2-D layers, we
    rank `inputs[k] * weights[k]` summands by how much each contributes to
    pushing the output toward zero, and emit one edit per influential weight.
    """
    view = la.view

    if view.is_one_dim:
        j = int(la.idx[-1])
        w_full = view.weight
        b_full = view.bias

        edits: list[WeightEdit] = [
            WeightEdit(
                view=view,
                type="weight",
                full_idx=full_weight_idx(view, j, 0),
                activation_idx=tuple(la.idx),
                activation_value=la.value,
                weight_value=w_full[j].detach().cpu(),
                influence=abs(la.value),
            )
        ]
        if get_biases and b_full is not None:
            edits.append(
                WeightEdit(
                    view=view,
                    type="bias",
                    full_idx=full_bias_idx(view, j),
                    activation_idx=tuple(la.idx),
                    activation_value=la.value,
                    weight_value=b_full[j].detach().cpu(),
                    influence=abs(float(b_full[j])),
                )
            )
        return edits

    # 2-D path.
    j = int(la.idx[-1])
    weights_row = _la_row_at(view, j).flatten()
    inputs_t = view.inputs
    if inputs_t is None:
        raise ValueError(f"view {view.name} has no captured inputs; did you call capture()?")
    inputs_for_la = inputs_t[tuple(int(i) for i in la.idx[:-1])].flatten()
    assert inputs_for_la.shape == weights_row.shape, (
        f"inputs.shape {inputs_for_la.shape} != weights.shape {weights_row.shape} "
        f"for view {view.name}"
    )

    bias_view = view.bias
    bias_scalar = bias_view[j] if bias_view is not None else torch.tensor(0.0)

    out_summands = inputs_for_la * weights_row
    out_total = float(torch.sum(out_summands).item())
    out_with_bias = out_total + float(bias_scalar.item())
    bias_same_sign = (out_with_bias < 0 and bias_scalar.item() < 0) or (
        out_with_bias > 0 and bias_scalar.item() > 0
    )

    if out_with_bias < 0:
        out_summands = -out_summands

    sorted_idxs = torch.argsort(out_summands)
    sorted_summands = out_summands[sorted_idxs]

    influences: dict[int, float] = {}
    running = 0.0
    for i in range(sorted_summands.numel()):
        s = float(sorted_summands[i].item())
        new_running = running + s
        if new_running > 0:
            influences[int(sorted_idxs[i].item())] = float(new_running) if running < 0 else s
        running = new_running

    edits = []
    for k, influence in influences.items():
        edits.append(
            WeightEdit(
                view=view,
                type="weight",
                full_idx=full_weight_idx(view, j, k),
                activation_idx=tuple(la.idx),
                activation_value=la.value,
                weight_value=weights_row[k].detach().cpu(),
                influence=influence,
            )
        )

    if (
        get_biases
        and bias_view is not None
        and float(bias_scalar.item()) != 0.0
        and bias_same_sign
    ):
        edits.append(
            WeightEdit(
                view=view,
                type="bias",
                full_idx=full_bias_idx(view, j),
                activation_idx=tuple(la.idx),
                activation_value=la.value,
                weight_value=bias_scalar.detach().cpu(),
                influence=abs(float(bias_scalar.item())),
            )
        )

    edits.sort(key=lambda e: e.influence if e.influence is not None else 0.0, reverse=True)
    return edits


def apply_edits(
    edits: list[WeightEdit],
    transform_fn: Callable[[WeightEdit], Any],
) -> None:
    """For each edit, write `transform_fn(edit)` into the target parameter at
    `edit.full_idx`. Targets `view.weight_param` for `type='weight'` and
    `view.bias_param` for `type='bias'`. Mutations are in-place."""
    with torch.no_grad():
        for e in edits:
            target = e.view.weight_param if e.type == "weight" else e.view.bias_param
            if target is None:
                raise ValueError(f"edit {e!r}: target param is None")
            target.data[e.full_idx] = transform_fn(e)


def remove_edits(edits: list[WeightEdit], model_type: str | None = None) -> None:
    """Zero out each entry. Exception: gemma-family norm weights get -1
    because gemma norms compute `(1 + w) * normalize(x)`. 
    BUT it's true only for the first three gemma generations."""
    cursed_models = ["gemma", "gemma2", "gemma3"]
    is_cursed = model_type in cursed_models

    def fn(e: WeightEdit) -> float:
        if is_cursed and e.view.is_one_dim and "norm" in e.view.name:
            return -1.0
        return 0.0

    apply_edits(edits, fn)


# =============================================================================
# Convenience: select the first N% of blocks matching a layer-type mask.
# =============================================================================


def simple_block_layer_selection(
    probes: dict[str, Probe] | Iterable[Probe],
    *,
    layer_type_mask: LALayerType,
    selection_ratio: float,
    n_total_blocks: int,
) -> list[LayerView]:
    """Pick layers of the given types in the first `round(selection_ratio *
    n_total_blocks)` blocks. (Uses `<` for the block-index cutoff — unlike
    the legacy `SimpleLayerSelection` which used `>`, an off-by-one quirk
    we explicitly drop in this rewrite.)"""
    n_hooked = int(round(n_total_blocks * selection_ratio))
    return select(probes, layer_types=layer_type_mask, block_idxs=range(n_hooked))
