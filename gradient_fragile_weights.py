"""Gradient-based fragile weights search.

Iteratively zero the weights with the largest "fragility score" computed from
the gradient of the LM loss on a small calibration set. We measure how
perplexity (PG19) reacts as more weights are removed.

Score variants:
  * abs_grad         |grad|
  * abs_grad_x_w     |grad * w|              (1st-order Taylor / OBD-ish saliency)
  * grad_sq_x_w_sq   (grad * w)**2           (square of the above)
  * abs_grad_div_w   |grad| / (|w| + eps)    (large grad on a tiny weight)

Layer filters: "all_linear", "mlp_down" (project-down only), "all" (every
2-D parameter, includes embeddings and head).

This file is intentionally standalone and only depends on `eval_util.compute_perplexity`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Callable

# cuBLAS reads this on first init; set before any CUDA work to enable
# `torch.use_deterministic_algorithms` for cuBLAS GEMM.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import dotenv
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_util import compute_perplexity
from transformers import pytorch_utils

dotenv.load_dotenv()


def _seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only because some HF kernels (embedding scatter, etc.) don't have
    # deterministic implementations; we want a reduction in noise, not a crash.
    torch.use_deterministic_algorithms(True, warn_only=True)

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


LINEAR_LIKE = (nn.Linear, pytorch_utils.Conv1D)

ATTN_PROJ_SUFFIXES = (
    "attn.c_attn",  # gpt2 fused q/k/v
    "attn.c_proj",  # gpt2 attention output
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.out_proj",  # opt
    "self_attn.qkv_proj",  # phi3 fused q/k/v
)

MLP_DOWN_PROJ_SUFFIXES = (
    "mlp.c_proj",  # gpt2
    "fc2",  # opt
    "mlp.down_proj",
    "mlp.experts.down_proj",  # gpt-oss direct expert parameter
)

OTHER_MLP_PROJ_SUFFIXES = (
    "mlp.c_fc",  # gpt2
    "fc1",  # opt
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.gate_up_proj",  # phi3 fused gate/up
    "mlp.experts.gate_up_proj",  # gpt-oss direct expert parameter
)

ROUTER_PROJ_SUFFIXES = (
    "block_sparse_moe.gate",  # mixtral router
    "mlp.router",  # gpt-oss router
)


def _strip_weight_leaf(name: str) -> str:
    for suffix in (".weight", ".bias"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _matches_suffix(path: str, suffix: str) -> bool:
    return path == suffix or path.endswith(f".{suffix}")


def _matches_numbered_expert_suffix(path: str, expert_weight_name: str) -> bool:
    parts = path.split(".")
    return (
        len(parts) >= 4
        and parts[-4] == "block_sparse_moe"
        and parts[-3] == "experts"
        and parts[-2].isdigit()
        and parts[-1] == expert_weight_name
    )


def _is_embedding_or_lm_head(path: str) -> bool:
    parts = path.lower().split(".")
    return "lm_head" in parts or any("embed" in part for part in parts)


def _is_candidate_weight(name: str, p: nn.Parameter) -> bool:
    leaf_name = name.rsplit(".", 1)[-1].lower()
    return p.is_floating_point() and p.dim() >= 2 and "bias" not in leaf_name


def _projection_roles(name_or_module_path: str) -> set[str]:
    path = _strip_weight_leaf(name_or_module_path)
    roles = set()

    if any(_matches_suffix(path, suffix) for suffix in ATTN_PROJ_SUFFIXES):
        roles.add("attn")
    if any(_matches_suffix(path, suffix) for suffix in MLP_DOWN_PROJ_SUFFIXES):
        roles.add("mlp_down")
    if any(_matches_suffix(path, suffix) for suffix in OTHER_MLP_PROJ_SUFFIXES):
        roles.add("mlp")
    if any(_matches_suffix(path, suffix) for suffix in ROUTER_PROJ_SUFFIXES):
        roles.add("router")

    if _matches_numbered_expert_suffix(path, "w2"):
        roles.add("mlp_down")
    if _matches_numbered_expert_suffix(path, "w1") or _matches_numbered_expert_suffix(
        path, "w3"
    ):
        roles.add("mlp")

    return roles


def _filter_accepts_roles(filter_name: str, roles: set[str]) -> bool:
    if filter_name == "all_linear":
        return bool(roles)
    if filter_name == "mlp_down":
        return "mlp_down" in roles
    if filter_name == "attn_only":
        return "attn" in roles
    if filter_name == "router_only":
        return "router" in roles
    raise ValueError(f"unknown filter: {filter_name}")


def _eligible_param_names(model: nn.Module, filter_name: str) -> set[str]:
    if filter_name == "all":
        return {
            name
            for name, p in model.named_parameters()
            if p.is_floating_point() and p.dim() >= 2
        }

    eligible = set()

    # Prefer module type discovery for ordinary dense projections. This covers
    # new architectures without needing to enumerate every possible module name.
    for module_name, module in model.named_modules():
        if not isinstance(module, LINEAR_LIKE):
            continue
        if _is_embedding_or_lm_head(module_name):
            continue

        roles = _projection_roles(module_name)
        if filter_name == "all_linear":
            roles.add("linear")
        elif not roles:
            continue

        if not _filter_accepts_roles(filter_name, roles):
            continue

        for param_name, p in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if _is_candidate_weight(full_name, p):
                eligible.add(full_name)

    # Some MoE implementations expose expert projections as direct parameters
    # rather than nn.Linear submodules. Include known projection paths by role.
    for name, p in model.named_parameters():
        if name in eligible or _is_embedding_or_lm_head(name):
            continue
        if not _is_candidate_weight(name, p):
            continue
        roles = _projection_roles(name)
        if _filter_accepts_roles(filter_name, roles):
            eligible.add(name)

    return eligible


def _layer_filter(
    model: nn.Module, filter_name: str
) -> tuple[Callable[[str, nn.Parameter], bool], set[str]]:
    eligible_names = _eligible_param_names(model, filter_name)
    return lambda n, p: n in eligible_names, eligible_names


def _score_fn(name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    eps = 1e-8
    if name == "abs_grad":
        return lambda g, w: g.abs()
    if name == "abs_grad_x_w":
        return lambda g, w: (g * w).abs()
    if name == "grad_sq_x_w_sq":
        return lambda g, w: (g * w) ** 2
    if name == "abs_grad_div_w":
        return lambda g, w: g.abs() / (w.abs() + eps)
    if name == "abs_w":
        # magnitude-only baseline (no gradient information used)
        return lambda g, w: w.abs()
    if name == "abs_grad_sq_x_w":
        # |g|^2 * |w|: weights with large gradient and large value
        return lambda g, w: (g * g) * w.abs()
    if name == "neg_abs_grad_x_w":
        # inverse saliency: pick the LEAST salient weights (sanity check)
        return lambda g, w: -(g * w).abs()
    if name == "neg_grad_x_w":
        # signed Taylor: ΔL on zeroing W ≈ -g·w. Pick weights with the
        # largest predicted loss INCREASE on removal (g·w most negative).
        return lambda g, w: -(g * w)
    if name == "pos_grad_x_w":
        # mirror of neg_grad_x_w: pick weights whose removal most DECREASES
        # loss (i.e. weights the model would benefit from losing).
        return lambda g, w: g * w
    if name == "neg_grad":
        # signed gradient alone (no weight). Tests whether the Taylor
        # `−g·w` benefits from the `w` factor or whether sign-of-g is enough.
        return lambda g, w: -g
    if name == "pos_grad":
        # mirror diagnostic.
        return lambda g, w: g
    raise ValueError(f"unknown score: {name}")


@dataclass
class IterResult:
    iteration: int
    n_zeroed_total: int
    ppl: float
    elapsed_s: float


def _build_calib_inputs(tokenizer, device, n_seqs: int, seq_len: int):
    ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train")
    texts = [t for t in ds["content"] if isinstance(t, str) and t.strip()]
    texts = texts[:n_seqs]

    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=seq_len,
        add_special_tokens=False,
    )
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    return input_ids, attn


def _build_calib_inputs_pattern(
    tokenizer, device, n_seqs: int, seq_len: int, pattern: str
):
    """Tile a short, predictable string to fill `seq_len` tokens, then
    replicate `n_seqs` times. After the first cycle the model's loss on a
    tiled pattern is near-zero, so gradients concentrate on the few weights
    that carry the predictive circuit — useful as a complement to a natural-
    text calibration set.
    """
    enc = tokenizer(pattern, add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"][0]
    if ids.numel() == 0:
        raise ValueError(f"calibration pattern tokenized to 0 tokens: {pattern!r}")
    n_repeats = (seq_len + ids.numel() - 1) // ids.numel()
    tiled = ids.repeat(n_repeats)[:seq_len]
    input_ids = tiled.unsqueeze(0).expand(n_seqs, -1).contiguous().to(device)
    attn = torch.ones_like(input_ids)
    return input_ids, attn


# Preset patterns. `--calib_source pattern:<name>` selects one; or pass the
# raw text via `--calib_pattern "..."`.
CALIB_PATTERN_PRESETS = {
    "pangram": "The quick brown fox jumps over the lazy dog. ",
    "count": "1 2 3 4 5 6 7 8 9 10 ",
    "count_to_words": "1 one 2 two 3 three 4 four 5 five 6",
    "newline": "\n",
    "space": " ",
    "period": ". ",
    "abc": "abcdefghijklmnopqrstuvwxyz ",
    "bos": "<|start_of_text|>",
}


def _accumulate_grads(model, input_ids, attn, micro_bs: int):
    model.zero_grad(set_to_none=True)
    n = input_ids.shape[0]
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_tokens = 0
    total_loss_value = 0.0

    for s in range(0, n, micro_bs):
        e = min(s + micro_bs, n)
        ids = input_ids[s:e]
        m = attn[s:e]

        logits = model(input_ids=ids, attention_mask=m).logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = ids[..., 1:].contiguous()
        shift_mask = m[..., 1:].contiguous()

        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_labels = shift_labels.view(-1)
        flat_mask = shift_mask.view(-1).bool()

        # mean over valid tokens in the whole calibration set: scale by 1/total_tokens later
        token_loss = loss_fn(flat_logits[flat_mask], flat_labels[flat_mask])
        token_loss.backward()
        total_loss_value += float(token_loss.detach())
        total_tokens += int(flat_mask.sum().item())

    # gradients now hold sum-of-token-losses gradient; that's fine: top-k is scale-invariant
    return total_loss_value / max(total_tokens, 1)


def _find_transformer_blocks(model: nn.Module) -> list[nn.Module]:
    """Locate the residual-stream block list. Mirrors massive_weights.ModelWrapper."""
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)  # gpt2-style
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)  # llama / gemma / smollm / phi3
    if (
        hasattr(model, "model")
        and hasattr(model.model, "decoder")
        and hasattr(model.model.decoder, "layers")
    ):
        return list(model.model.decoder.layers)  # opt
    raise ValueError(
        "could not locate transformer blocks for activation hooking; "
        "extend _find_transformer_blocks for this architecture"
    )


def _accumulate_grads_from_activations(
    model, input_ids, attn, micro_bs: int, act_topk: int
):
    """Backprop from the top-K largest squared residual-stream activations.

    `p.grad` ends up holding ∂(Σ top-K a²)/∂W instead of ∂L/∂W. The existing
    score functions then become first-order Taylor estimates of how the
    massive activations change when a weight is zeroed:
        abs_grad_x_w  →  |∂A*/∂W · W|
    """
    model.zero_grad(set_to_none=True)
    blocks = _find_transformer_blocks(model)
    n = input_ids.shape[0]
    total_score = 0.0
    n_micro = 0

    for s in range(0, n, micro_bs):
        e = min(s + micro_bs, n)
        ids = input_ids[s:e]
        m = attn[s:e]

        captured: list[torch.Tensor] = []

        def _hook(_mod, _inp, out, _captured=captured):
            # block forward returns (hidden_states, ...) on most architectures
            h = out[0] if isinstance(out, tuple) else out
            _captured.append(h)

        handles = [b.register_forward_hook(_hook) for b in blocks]
        try:
            _ = model(input_ids=ids, attention_mask=m).logits
        finally:
            for h in handles:
                h.remove()

        if not captured:
            raise RuntimeError("activation hooks captured nothing")

        # Flatten every captured residual-stream tensor and pick the global
        # top-K |a|² across all blocks/positions/channels. topk's gradient
        # flows only through the selected entries — which is exactly the set
        # of "largest activations" we want to attribute.
        flat_squared = torch.cat([h.float().pow(2).flatten() for h in captured])
        kk = min(act_topk, flat_squared.numel())
        top_vals, _ = torch.topk(flat_squared, kk)
        scalar = top_vals.sum()
        scalar.backward()

        total_score += float(scalar.detach())
        n_micro += 1
        del captured, flat_squared, top_vals, scalar

    return total_score / max(n_micro, 1)


def _select_topk_zero_mask(
    model: nn.Module,
    layer_filter: Callable[[str, nn.Parameter], bool],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    k: int,
    already_zero_indices: dict[str, set[int]],
    score_chunk_size: int,
):
    # Two-pass top-k across all selected parameters. Score each tensor in
    # bounded chunks so large models never materialize a full score tensor.
    candidate_scores = []  # (score_value_tensor[k_local], flat_idx_tensor[k_local], name)
    for name, p in model.named_parameters():
        if not layer_filter(name, p):
            continue
        if p.grad is None:
            continue
        if not p.is_contiguous() or not p.grad.is_contiguous():
            raise ValueError(
                f"chunked scoring expects contiguous parameter/grad: {name}"
            )

        flat_grad = p.grad.detach().view(-1)
        flat_weight = p.detach().view(-1)
        zeroed = already_zero_indices.get(name, set())

        for chunk_start in range(0, flat_weight.numel(), score_chunk_size):
            chunk_end = min(chunk_start + score_chunk_size, flat_weight.numel())
            scores = score_fn(
                flat_grad[chunk_start:chunk_end],
                flat_weight[chunk_start:chunk_end],
            )

            if zeroed:
                zeroed_in_chunk = [
                    idx - chunk_start
                    for idx in zeroed
                    if chunk_start <= idx < chunk_end
                ]
                if zeroed_in_chunk:
                    scores[
                        torch.tensor(
                            zeroed_in_chunk, device=scores.device, dtype=torch.long
                        )
                    ] = -float("inf")

            kk = min(k, scores.numel())
            top_vals, top_idx = torch.topk(scores, kk)
            finite = torch.isfinite(top_vals)
            if not finite.any():
                continue
            candidate_scores.append(
                (
                    top_vals[finite].detach().float().cpu(),
                    (top_idx[finite] + chunk_start).detach().cpu(),
                    name,
                )
            )

    if not candidate_scores:
        return {}, float("nan")

    # merge to find a global top-k
    all_vals = torch.cat([cs[0] for cs in candidate_scores])
    if all_vals.numel() == 0:
        return {}, float("nan")
    kk = min(k, all_vals.numel())
    glob_top_vals, glob_top_idx = torch.topk(all_vals, kk)
    threshold = glob_top_vals[-1].item()

    # Build per-parameter flat indices of newly selected positions.
    new_zero_positions: dict[str, list[int]] = {}
    offsets = [0]
    for cs in candidate_scores:
        offsets.append(offsets[-1] + cs[0].numel())

    selected = set(glob_top_idx.tolist())
    for ci, (top_vals, top_idx, name) in enumerate(candidate_scores):
        start = offsets[ci]
        for li, flat_idx in enumerate(top_idx.tolist()):
            if (start + li) in selected:
                new_zero_positions.setdefault(name, []).append(flat_idx)

    return new_zero_positions, threshold


def _streaming_topk_for_tensor(
    flat_grad, flat_weight, score_fn, k, chunk_size, already_zero_set
):
    """Score a flat (grad, weight) pair in chunks; return per-tensor top-K
    as (top_vals, top_idx) on the input device. Avoids materializing a full
    score tensor for one parameter."""
    chunk_top_vals = []
    chunk_top_idx = []
    n = flat_weight.numel()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        scores = score_fn(flat_grad[start:end], flat_weight[start:end])
        if already_zero_set:
            zeroed_in_chunk = [
                idx - start for idx in already_zero_set if start <= idx < end
            ]
            if zeroed_in_chunk:
                scores[
                    torch.tensor(
                        zeroed_in_chunk, device=scores.device, dtype=torch.long
                    )
                ] = -float("inf")
        kk = min(k, scores.numel())
        top_vals, top_idx = torch.topk(scores, kk)
        finite = torch.isfinite(top_vals)
        if finite.any():
            chunk_top_vals.append(top_vals[finite])
            chunk_top_idx.append(top_idx[finite] + start)
    if not chunk_top_vals:
        return (
            torch.empty(0, device=flat_grad.device),
            torch.empty(0, device=flat_grad.device, dtype=torch.long),
        )
    all_vals = torch.cat(chunk_top_vals)
    all_idx = torch.cat(chunk_top_idx)
    kk = min(k, all_vals.numel())
    top_vals, sel = torch.topk(all_vals, kk)
    return top_vals, all_idx[sel]


def _merge_per_param_topk(candidates, k):
    """candidates: list of (vals_cpu, idx_cpu, name).

    Returns (new_zero_positions, threshold)."""
    if not candidates:
        return {}, float("nan")
    all_vals = torch.cat([cs[0] for cs in candidates])
    if all_vals.numel() == 0:
        return {}, float("nan")
    kk = min(k, all_vals.numel())
    glob_top_vals, glob_top_idx = torch.topk(all_vals, kk)
    threshold = glob_top_vals[-1].item()
    offsets = [0]
    for cs in candidates:
        offsets.append(offsets[-1] + cs[0].numel())
    selected = set(glob_top_idx.tolist())
    new_zero_positions: dict[str, list[int]] = {}
    for ci, (top_vals, top_idx, name) in enumerate(candidates):
        start = offsets[ci]
        for li, flat_idx in enumerate(top_idx.tolist()):
            if (start + li) in selected:
                new_zero_positions.setdefault(name, []).append(flat_idx)
    return new_zero_positions, threshold


class StreamingGradTopK:
    """Per-parameter streaming top-K via `register_post_accumulate_grad_hook`.

    Each eligible parameter registers a hook that runs as soon as its
    gradient finishes accumulating in the *current* backward call. The hook
    moves the gradient to CPU (additive across micro-batches) and frees the
    GPU gradient buffer immediately. After all backward calls finish,
    `select()` ships each per-param CPU gradient back to its parameter's
    GPU one at a time, scores it chunked, builds a per-parameter top-K,
    and merges into a global top-K.

    Peak GPU gradient memory ≈ size of the largest single eligible tensor,
    instead of the full eligible-pool gradient buffer. CPU memory ≈ one
    full gradient buffer (in the parameter's dtype).

    Math is equivalent to the non-streaming `_select_topk_zero_mask`
    (associativity of top-K), but floating-point order differs slightly,
    so per-iteration ties can resolve to different indices. For the
    canonical SUMMARY trajectories use streaming=False; for large models
    that don't fit a full gradient buffer use streaming=True.
    """

    def __init__(self, model, eligible_names, score_fn, k, chunk_size, already_zero):
        self.score_fn = score_fn
        self.k = k
        self.chunk_size = chunk_size
        self.already_zero = already_zero
        self.cpu_grads: dict[str, torch.Tensor] = {}
        self.handles: list = []
        self.name_to_param = dict(model.named_parameters())
        for name in eligible_names:
            p = self.name_to_param.get(name)
            if p is None or not p.requires_grad:
                continue
            self.handles.append(
                p.register_post_accumulate_grad_hook(self._make_hook(name))
            )

    def _make_hook(self, name):
        cpu_grads = self.cpu_grads

        def _hook(p):
            if p.grad is None:
                return
            g_cpu = p.grad.detach().to("cpu", copy=True)
            if name in cpu_grads:
                cpu_grads[name].add_(g_cpu)
            else:
                cpu_grads[name] = g_cpu
            p.grad = None

        return _hook

    def select(self):
        candidate_scores = []
        for name, g_cpu in self.cpu_grads.items():
            p = self.name_to_param[name]
            if not p.is_contiguous():
                raise ValueError(
                    f"streaming top-K expects contiguous parameter: {name}"
                )
            zeroed = self.already_zero.get(name, set())
            g_gpu = g_cpu.to(p.device).view(-1).contiguous()
            flat_w = p.detach().view(-1)
            top_vals, top_idx = _streaming_topk_for_tensor(
                g_gpu, flat_w, self.score_fn, self.k, self.chunk_size, zeroed
            )
            del g_gpu
            if top_vals.numel():
                candidate_scores.append(
                    (
                        top_vals.detach().float().cpu(),
                        top_idx.detach().cpu(),
                        name,
                    )
                )
        return _merge_per_param_topk(candidate_scores, self.k)

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.cpu_grads.clear()


def _apply_zeros(model, new_positions, already_zero_indices):
    n_zeroed = 0
    name_to_param = dict(model.named_parameters())
    with torch.no_grad():
        for name, idxs in new_positions.items():
            p = name_to_param[name]
            if not p.is_contiguous():
                raise ValueError(
                    f"chunked zeroing expects contiguous parameter: {name}"
                )
            flat = p.view(-1)
            index_tensor = torch.tensor(idxs, device=p.device, dtype=torch.long)
            flat[index_tensor] = 0
            already_zero_indices.setdefault(name, set()).update(idxs)
            n_zeroed += len(idxs)
    return n_zeroed


def run_experiment(
    model_name: str,
    score: str,
    layer_filter: str,
    n_iterations: int,
    k_per_iter: int,
    n_calib_seqs: int,
    calib_seq_len: int,
    eval_n_samples: int,
    eval_max_len: int,
    eval_batch_size: int,
    micro_bs: int,
    out_path: str | None,
    dtype=torch.bfloat16,
    calib_source: str = "codeparrot",
    calib_pattern: str | None = None,
    seed: int = 0,
    deterministic: bool = True,
    score_chunk_size: int = 4_000_000,
    grad_source: str = "loss",
    act_topk: int = 64,
    device_map: str = "cuda",
    gradient_checkpointing: bool = False,
    streaming_topk: bool = False,
):
    print(
        f"\n========== {model_name} | score={score} | filter={layer_filter} | "
        f"k_per_iter={k_per_iter} | calib={calib_source} | grad_source={grad_source}"
        f"{f' | act_topk={act_topk}' if grad_source == 'activations' else ''}"
        f" | device_map={device_map}"
        f"{' | gc' if gradient_checkpointing else ''}"
        f"{' | streaming' if streaming_topk else ''} ==========",
        flush=True,
    )
    t_start = time.time()

    if deterministic:
        _seed_everything(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
    )
    model.config.use_cache = False
    if gradient_checkpointing:
        # `use_reentrant=False` is the modern path and works with custom
        # forward hooks (the activation-grad source uses them).
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    sel_filter, eligible_names = _layer_filter(model, layer_filter)
    if not eligible_names:
        raise ValueError(f"filter '{layer_filter}' did not match any parameters")
    for name, p in model.named_parameters():
        p.requires_grad_(name in eligible_names)

    # With device_map="auto" the input embedding may live on a non-cuda:0
    # device. Inputs have to be on the same device as the embedding layer.
    embed = model.get_input_embeddings()
    device = (
        embed.weight.device if embed is not None else next(model.parameters()).device
    )
    if calib_source == "codeparrot":
        input_ids, attn = _build_calib_inputs(
            tokenizer, device, n_calib_seqs, calib_seq_len
        )
    elif calib_source == "pattern":
        if not calib_pattern:
            raise ValueError("calib_source='pattern' requires --calib_pattern")
        input_ids, attn = _build_calib_inputs_pattern(
            tokenizer, device, n_calib_seqs, calib_seq_len, calib_pattern
        )
        print(
            f"calib pattern: {calib_pattern!r} → {input_ids.shape[1]} tokens × "
            f"{input_ids.shape[0]} seqs",
            flush=True,
        )
    else:
        raise ValueError(f"unknown calib_source: {calib_source}")

    sel_score = _score_fn(score)
    already_zero_indices: dict[str, set[int]] = {}

    # baseline ppl
    model.eval()
    with torch.no_grad():
        ppl0 = float(
            compute_perplexity(
                model,
                tokenizer,
                "codeparrot/codeparrot-clean-valid",
                dataset_field="content",
                dataset_partition="train",
                limit=eval_n_samples,
                max_length=eval_max_len,
                batch_size=eval_batch_size,
                add_start_token=True,
            )
        )
    print(f"baseline ppl = {ppl0:.4f}", flush=True)

    results: list[IterResult] = [IterResult(0, 0, ppl0, time.time() - t_start)]
    n_zeroed_total = 0

    # count how many params are eligible at all
    n_total = sum(p.numel() for p in model.parameters())
    n_eligible = sum(p.numel() for n, p in model.named_parameters() if sel_filter(n, p))
    print(f"total model params: {n_total:,}", flush=True)
    print(
        f"eligible tensors under filter '{layer_filter}': {len(eligible_names):,}",
        flush=True,
    )
    print(
        f"eligible params under filter '{layer_filter}': {n_eligible:,} "
        f"({100 * n_eligible / n_total:.1f}% of total)",
        flush=True,
    )

    for it in range(1, n_iterations + 1):
        model.train()
        streamer = None
        if streaming_topk:
            streamer = StreamingGradTopK(
                model,
                eligible_names,
                sel_score,
                k_per_iter,
                score_chunk_size,
                already_zero_indices,
            )
        if grad_source == "loss":
            loss = _accumulate_grads(model, input_ids, attn, micro_bs)
        elif grad_source == "activations":
            loss = _accumulate_grads_from_activations(
                model, input_ids, attn, micro_bs, act_topk
            )
        else:
            raise ValueError(f"unknown grad_source: {grad_source}")
        if streamer is not None:
            new_positions, thresh = streamer.select()
            streamer.close()
        else:
            new_positions, thresh = _select_topk_zero_mask(
                model,
                sel_filter,
                sel_score,
                k_per_iter,
                already_zero_indices,
                score_chunk_size,
            )
        n_new = _apply_zeros(model, new_positions, already_zero_indices)
        n_zeroed_total += n_new
        # zero out gradients to free memory
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        model.eval()
        with torch.no_grad():
            ppl = float(
                compute_perplexity(
                    model,
                    tokenizer,
                    "codeparrot/codeparrot-clean-valid",
                    dataset_field="content",
                    dataset_partition="train",
                    limit=eval_n_samples,
                    max_length=eval_max_len,
                    batch_size=eval_batch_size,
                    add_start_token=True,
                )
            )
        elapsed = time.time() - t_start
        print(
            f"iter {it:2d}: zeroed_total={n_zeroed_total:>7d}  "
            f"calib_loss={loss:.4f}  thresh={thresh:.3e}  ppl={ppl:.4f}  "
            f"({elapsed:.1f}s)",
            flush=True,
        )
        results.append(IterResult(it, n_zeroed_total, ppl, elapsed))

        if ppl > 1e6 or not (ppl == ppl):
            print("ppl exploded; stopping early.", flush=True)
            break

    # cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(
                {
                    "model": model_name,
                    "score": score,
                    "layer_filter": layer_filter,
                    "n_iterations": n_iterations,
                    "k_per_iter": k_per_iter,
                    "n_calib_seqs": n_calib_seqs,
                    "calib_seq_len": calib_seq_len,
                    "eval_n_samples": eval_n_samples,
                    "eval_max_len": eval_max_len,
                    "eval_batch_size": eval_batch_size,
                    "micro_bs": micro_bs,
                    "dtype": str(dtype),
                    "calib_source": calib_source,
                    "calib_pattern": calib_pattern
                    if calib_source == "pattern"
                    else None,
                    "seed": seed,
                    "deterministic": deterministic,
                    "score_chunk_size": score_chunk_size,
                    "grad_source": grad_source,
                    "act_topk": act_topk if grad_source == "activations" else None,
                    "device_map": device_map,
                    "gradient_checkpointing": gradient_checkpointing,
                    "streaming_topk": streaming_topk,
                    "results": [asdict(r) for r in results],
                },
                f,
                indent=2,
            )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument(
        "--score",
        default="abs_grad",
        choices=[
            "abs_grad",
            "abs_grad_x_w",
            "grad_sq_x_w_sq",
            "abs_grad_div_w",
            "abs_w",
            "abs_grad_sq_x_w",
            "neg_abs_grad_x_w",
            "neg_grad_x_w",
            "pos_grad_x_w",
            "neg_grad",
            "pos_grad",
        ],
    )
    p.add_argument(
        "--filter",
        default="all_linear",
        choices=["all", "all_linear", "mlp_down", "attn_only", "router_only"],
    )
    p.add_argument("--n_iterations", type=int, default=10)
    p.add_argument("--k_per_iter", type=int, default=1000)
    p.add_argument("--n_calib_seqs", type=int, default=8)
    p.add_argument("--calib_seq_len", type=int, default=512)
    p.add_argument("--eval_n_samples", type=int, default=25)
    p.add_argument("--eval_max_len", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--micro_bs", type=int, default=2)
    p.add_argument(
        "--score_chunk_size",
        type=int,
        default=4_000_000,
        help="Number of parameter elements to score at once during top-k selection.",
    )
    p.add_argument("--out", default=None)
    p.add_argument(
        "--calib_source",
        default="codeparrot",
        choices=["codeparrot", "pattern"],
        help="codeparrot (default, current behavior) or a tiled predictable pattern",
    )
    p.add_argument(
        "--calib_pattern",
        default=None,
        help=(
            "Used iff --calib_source=pattern. Pass either a preset name "
            f"({'/'.join(CALIB_PATTERN_PRESETS)}) or a literal string to tile."
        ),
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--no_deterministic",
        action="store_true",
        help="Skip seed/cudnn/cublas determinism setup (faster, but noisy across runs).",
    )
    p.add_argument(
        "--grad_source",
        default="loss",
        choices=["loss", "activations"],
        help=(
            "Scalar to backprop from when computing p.grad. "
            "'loss' = LM cross-entropy (default). "
            "'activations' = Σ top-K residual-stream a² across all blocks; "
            "with --score abs_grad_x_w this becomes |∂A*/∂W · W|, the "
            "first-order Taylor estimate of how the massive activations "
            "change when W is zeroed."
        ),
    )
    p.add_argument(
        "--act_topk",
        type=int,
        default=64,
        help=(
            "Used iff --grad_source=activations. Number of largest |a|² "
            "entries (across all hooked blocks/positions/channels) to sum "
            "into the backprop scalar."
        ),
    )
    p.add_argument(
        "--device_map",
        default="cuda",
        choices=["cuda", "auto"],
        help=(
            "Where to place the model. 'cuda' (default) requires the whole "
            "model + gradient buffer to fit on one GPU. 'auto' uses HF "
            "Accelerate to spread blocks across all visible GPUs (pipeline "
            "parallel) — required for models that don't fit on one card."
        ),
    )
    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help=(
            "Recompute activations during backward instead of storing them. "
            "Saves ~half of activation memory at ~33%% extra compute. Off by "
            "default — turn on for models where activations are the bottleneck."
        ),
    )
    p.add_argument(
        "--streaming_topk",
        action="store_true",
        help=(
            "Score gradients as they accumulate (per-parameter), via "
            "register_post_accumulate_grad_hook, and stream them to CPU. "
            "Peak GPU gradient memory drops from full eligible-pool to the "
            "largest single tensor. Off by default — turn on for models "
            "whose gradient buffer is the bottleneck. Selection is "
            "mathematically equivalent to non-streaming but floating-point "
            "tie-breaks may differ."
        ),
    )
    args = p.parse_args()

    pattern = args.calib_pattern
    if pattern is not None and pattern in CALIB_PATTERN_PRESETS:
        pattern = CALIB_PATTERN_PRESETS[pattern]

    run_experiment(
        model_name=args.model,
        score=args.score,
        layer_filter=args.filter,
        n_iterations=args.n_iterations,
        k_per_iter=args.k_per_iter,
        n_calib_seqs=args.n_calib_seqs,
        calib_seq_len=args.calib_seq_len,
        eval_n_samples=args.eval_n_samples,
        eval_max_len=args.eval_max_len,
        eval_batch_size=args.eval_batch_size,
        micro_bs=args.micro_bs,
        out_path=args.out,
        calib_source=args.calib_source,
        calib_pattern=pattern,
        seed=args.seed,
        deterministic=not args.no_deterministic,
        score_chunk_size=args.score_chunk_size,
        grad_source=args.grad_source,
        act_topk=args.act_topk,
        device_map=args.device_map,
        gradient_checkpointing=args.gradient_checkpointing,
        streaming_topk=args.streaming_topk,
        # dtype=torch.float32,
    )


if __name__ == "__main__":
    main()
