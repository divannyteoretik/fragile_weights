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
import time
from dataclasses import dataclass, asdict
from typing import Callable

import dotenv
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_util import compute_perplexity


dotenv.load_dotenv()

MLP_DOWN_NAMES = (
    "mlp.down_proj",  # llama / smollm / gemma / mistral / qwen / olmo
    "mlp.c_proj",  # gpt2
    "fc2",  # opt
)

ATTN_OUT_NAMES = (
    "self_attn.o_proj",  # llama-family
    "self_attn.out_proj",  # opt
    "attn.c_proj",  # gpt2 (note: same suffix as MLP for gpt2; we exclude attn separately)
)


def _is_linear_param(name: str, p: nn.Parameter) -> bool:
    if p.dim() != 2:
        return False
    if "embed" in name.lower() or name.endswith("lm_head.weight"):
        return False
    return True


def _is_mlp_down(name: str) -> bool:
    return any(s in name for s in MLP_DOWN_NAMES)


def _layer_filter(filter_name: str) -> Callable[[str, nn.Parameter], bool]:
    if filter_name == "all":
        return lambda n, p: p.dim() >= 2
    if filter_name == "all_linear":
        return _is_linear_param
    if filter_name == "mlp_down":
        return lambda n, p: _is_linear_param(n, p) and _is_mlp_down(n)
    if filter_name == "attn_only":
        return lambda n, p: _is_linear_param(n, p) and ("self_attn" in n or "attn" in n)
    raise ValueError(f"unknown filter: {filter_name}")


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


def _select_topk_zero_mask(
    model: nn.Module,
    layer_filter: Callable[[str, nn.Parameter], bool],
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    k: int,
    already_zero_masks: dict[str, torch.Tensor],
):
    # Two-pass top-k across all selected parameters (avoid concatenating into a
    # giant tensor when models get large).
    # Pass 1: find a global threshold via per-param top-k merging.
    candidate_scores = []  # (score_value_tensor[k_local], name)
    for name, p in model.named_parameters():
        if not layer_filter(name, p):
            continue
        if p.grad is None:
            continue
        s = score_fn(p.grad.detach(), p.detach())
        if name in already_zero_masks:
            s = s.masked_fill(already_zero_masks[name], -float("inf"))
        # never reselect already-zero positions (weight is exactly 0): those
        # would have score 0 for grad*w and abs_grad_div_w would explode
        # (handled via mask below)
        flat = s.flatten()
        kk = min(k, flat.numel())
        top_vals, top_idx = torch.topk(flat, kk)
        candidate_scores.append((top_vals.cpu(), top_idx.cpu(), name, p.shape))

    # merge to find a global top-k
    all_vals = torch.cat([cs[0] for cs in candidate_scores])
    if all_vals.numel() == 0:
        return {}
    kk = min(k, all_vals.numel())
    glob_top_vals, glob_top_idx = torch.topk(all_vals, kk)
    threshold = glob_top_vals[-1].item()

    # Build per-parameter masks of newly selected positions.
    new_zero_positions: dict[str, list[tuple[int, ...]]] = {}
    offsets = [0]
    for cs in candidate_scores:
        offsets.append(offsets[-1] + cs[0].numel())

    selected = set(glob_top_idx.tolist())
    for ci, (top_vals, top_idx, name, shape) in enumerate(candidate_scores):
        start = offsets[ci]
        for li, gi in enumerate(top_idx.tolist()):
            if (start + li) in selected:
                # unravel gi over `shape`
                idx = []
                rem = gi
                for s_dim in reversed(shape):
                    idx.append(rem % s_dim)
                    rem = rem // s_dim
                idx.reverse()
                new_zero_positions.setdefault(name, []).append(tuple(idx))

    return new_zero_positions, threshold


def _apply_zeros(model, new_positions, already_zero_masks):
    n_zeroed = 0
    name_to_param = dict(model.named_parameters())
    with torch.no_grad():
        for name, idxs in new_positions.items():
            p = name_to_param[name]
            if name not in already_zero_masks:
                already_zero_masks[name] = torch.zeros_like(p, dtype=torch.bool)
            for idx in idxs:
                p[idx] = 0
                already_zero_masks[name][idx] = True
                n_zeroed += 1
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
):
    print(
        f"\n========== {model_name} | score={score} | filter={layer_filter} | "
        f"k_per_iter={k_per_iter} ==========",
        flush=True,
    )
    t_start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="cuda",
    )
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(True)

    device = next(model.parameters()).device
    input_ids, attn = _build_calib_inputs(
        tokenizer, device, n_calib_seqs, calib_seq_len
    )

    sel_filter = _layer_filter(layer_filter)
    sel_score = _score_fn(score)
    already_zero_masks: dict[str, torch.Tensor] = {}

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
    n_eligible = sum(p.numel() for n, p in model.named_parameters() if sel_filter(n, p))
    print(f"eligible params under filter '{layer_filter}': {n_eligible:,}", flush=True)

    for it in range(1, n_iterations + 1):
        model.train()
        loss = _accumulate_grads(model, input_ids, attn, micro_bs)
        new_positions, thresh = _select_topk_zero_mask(
            model, sel_filter, sel_score, k_per_iter, already_zero_masks
        )
        n_new = _apply_zeros(model, new_positions, already_zero_masks)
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
        ],
    )
    p.add_argument(
        "--filter",
        default="all_linear",
        choices=["all", "all_linear", "mlp_down", "attn_only"],
    )
    p.add_argument("--n_iterations", type=int, default=10)
    p.add_argument("--k_per_iter", type=int, default=1000)
    p.add_argument("--n_calib_seqs", type=int, default=8)
    p.add_argument("--calib_seq_len", type=int, default=512)
    p.add_argument("--eval_n_samples", type=int, default=25)
    p.add_argument("--eval_max_len", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--micro_bs", type=int, default=2)
    p.add_argument("--out", default=None)
    args = p.parse_args()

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
    )


if __name__ == "__main__":
    main()
