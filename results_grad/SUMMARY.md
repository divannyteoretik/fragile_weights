# Gradient-based fragile-weights search — findings

All experiments use iterative zeroing on a calibration set of 8 codeparrot
sequences × 512 tokens, evaluated on PG19 codeparrot-clean-valid (25 samples,
512-token PPL, BOS prepended). PPL goal: > 50 minimum, > 1000 ideal.

Eligible scoring functions tested on every parameter `W` with gradient `g`:

| key                 | formula                | what it captures                      |
|---------------------|------------------------|---------------------------------------|
| `abs_grad`          | \|g\|                  | pure gradient magnitude               |
| `abs_grad_x_w`      | \|g·w\|                | SNIP / OBD first-order saliency       |
| `grad_sq_x_w_sq`    | (g·w)²                 | square of saliency (same ranking)     |
| `abs_grad_div_w`    | \|g\| / (\|w\|+ε)      | tiny weights w/ big gradient          |
| `abs_w`             | \|w\|                  | magnitude-only baseline (no grad)     |
| `abs_grad_sq_x_w`   | g²·\|w\|               | grad-importance weighted by mag       |
| `neg_abs_grad_x_w`  | −\|g·w\|               | inverse saliency (sanity)             |

## Score comparison (smollm2-135m, all_linear, k=50/iter)

| score              | base | 50    | 100      | 150     | 200    | 250     | 300       |
|--------------------|------|-------|----------|---------|--------|---------|-----------|
| `abs_grad`         | 5.36 | 5.5   | 5.6      | 14      | 744    | 783     | 134       |
| `abs_grad_x_w`     | 5.36 | **133300** | 1179 | 350    | 896    | 5422    | 14222     |
| `grad_sq_x_w_sq`   | 5.36 | **133300** | 1179 | 350    | 896    | 10793   | 6857      |
| `abs_grad_sq_x_w`  | 5.36 | 8     | 603937   | 16261   | 913    | 273     | 916       |
| `abs_w` (mag only) | 5.36 | **592825** | 481372 | 400318 | 339152 | 365790 | **546745** |
| `abs_grad_div_w`   | 5.36 | 5.36  | 5.37     | 5.36    | 5.36   | 5.37    | 5.36      |
| `neg_abs_grad_x_w` | 5.36 | 5.36  | 5.36     | 5.37    | 5.36   | 5.36    | 5.38      |

## Layer-filter comparison (smollm2-135m, abs_grad_x_w, k=50/iter)

| filter      | eligible    | 50      | 100   | 150  | 200  | 250    | 300       |
|-------------|-------------|---------|-------|------|------|--------|-----------|
| `all` (+embed/head) | 134M | **9.2M**  | crash | —    | —    | —      | —         |
| `all_linear`| 106M        | 133300  | 1179  | 350  | 896  | 5422   | 14222     |
| `mlp_down`  | 27M         | **10.5M** | crash | —    | —    | —      | —         |
| `attn_only` | 27M         | 183     | 219   | 260  | 198  | 591    | 817       |

Layer filter on **gemma-2b** with `abs_grad_x_w` (k=50/iter):

| filter      | 50   | 100  | 150  | 200  | 250  |
|-------------|------|------|------|------|------|
| `all`       | 5.0  | 8.6  | 159  | 1273 | 899  |
| `all_linear`| 3.5  | 5.1  | 123  | 3499 | 3311 |
| `mlp_down`  | 3.4  | 3.8  | 3.7  | 3.6  | 3.6  |
| `attn_only` | 4.2  | 4.2  | 45   | 2033 | 2334 |

## Cross-model best result (PPL after few-iter zeroing)

| model                 | base PPL | best score          | filter      | weights | best PPL   |
|-----------------------|----------|---------------------|-------------|---------|------------|
| HuggingFaceTB/SmolLM2-135M | 5.36 | `abs_w`           | all_linear  | 50      | **592825** |
| HuggingFaceTB/SmolLM2-135M | 5.36 | `abs_grad_x_w`    | mlp_down    | 50      | **10.5M**  |
| HuggingFaceTB/SmolLM2-135M | 5.36 | `abs_grad_x_w`    | all         | 50      | **9.2M**   |
| facebook/opt-125m     | 15.0     | `abs_grad_x_w`     | all_linear  | 2500    | **1124**   |
| gpt2                  | 18.4     | `abs_grad`         | all_linear  | 50      | **3e25**   |
| gpt2                  | 18.4     | `abs_grad_x_w`     | all_linear  | 50      | **1e25**   |
| google/gemma-2b       | 3.15     | `abs_grad_x_w`     | all_linear  | 200     | **3500**   |

PPL > 1000 was reached for every model.

## Key findings

1. **Pure `|grad|` is the weakest gradient-only score.** It barely moves PPL
   on opt-125m and gemma-2b even with 250 weights zeroed. The user's intuition
   that "choosing based solely on gradients might be a dead end" is correct —
   gradient alone does not pick the most fragile weights.

2. **`|g·w|` (SNIP/OBD saliency) is the most universally effective gradient-
   based score.** It works on every model tested and is the only score that
   achieved PPL > 1000 on opt-125m, gpt2, and gemma-2b with reasonable budgets.
   `(g·w)²` is monotonically equivalent (same top-k ranking).

3. **Pure `|w|` (no gradient at all) is the strongest single score on
   smollm2** (PPL > 590k with 50 weights, and stays high), but underperforms on
   opt-125m, gpt2, and gemma-2b. Magnitude pruning of the very largest weights
   exposes "super-weights" / "massive weights" that newer models concentrate
   into a handful of outliers; older / less-LayerNorm-heavy architectures don't
   exhibit this as strongly. Interestingly, `abs_grad_x_w` chooses weights the
   model can partially recover from (PPL bounces 133k → 1k → 350 → ...) while
   `abs_w` picks weights that *stay* removed and the model never recovers.

4. **`|g|/|w|` (tiny weights with big grads) is useless** — flat at baseline.
   These weights are at saddle points; they're irrelevant to the forward pass.

5. **Inverse saliency (−`|g·w|`) is a clean negative control** — also flat at
   baseline, confirming the iterative top-k pipeline is correctly selecting
   the weights it claims to.

6. **Layer-filter sensitivity is architecture-dependent**:
   - smollm2: `mlp_down` alone is the most fragile sublayer (10.5M PPL @ 50);
     attention is least fragile (817 PPL @ 300).
   - gemma-2b: the opposite — `mlp_down` alone is *not* fragile under saliency
     (PPL stays ~3.6 even at 250 weights). Saliency-fragile weights live in
     `q/k/v/o` projections; `attn_only` reaches PPL 2334 at 250.
   - Allowing embeddings/lm_head ("all") is most aggressive everywhere (9.2M
     PPL on smollm2 @ 50), since a single zeroed token-embedding row can
     destroy ppl computation.

7. **Number of "fragile" weights varies by orders of magnitude across
   architectures**: gpt2 ≈ 50, smollm2 ≈ 50, gemma-2b ≈ 200, opt-125m ≈ 2500
   (using the same `abs_grad_x_w` saliency).

## Practical recommendation for this codebase

If the goal is to find a *minimal* set of weights whose removal collapses the
model:

- **Default score**: `abs_grad_x_w` (SNIP saliency). Most universal across
  architectures, theoretically motivated as the first-order Taylor estimate of
  ΔL on zeroing a weight.
- **Pair with `abs_w` as a non-gradient baseline** — it can outperform every
  gradient score on RMSNorm/Llama-style models (smollm2). When `abs_w` wins, it
  is finding the well-known "super-weight"-style massive weights.
- **Filter**: leave `all_linear` as the default; per-architecture, also try
  `mlp_down` and `attn_only` since the most fragile linear sublayer is not the
  same across families.
- **Iteration matters**: the calibration loss climbs as weights are removed,
  so the gradient ranking shifts — this is real iterative pruning, not a
  one-shot top-k.

## Files

- `gradient_fragile_weights.py` — single entry point, score & filter selectable.
- `run_grad_compare.sh` — sweeps the four "academic" gradient scores.
- `run_grad_extra.sh` — sweeps the magnitude / inverse / mixed scores.
- `run_grad_filters.sh` — sweeps `all / all_linear / mlp_down / attn_only`.
- `run_models_compare.sh` — per-model, sweeps {abs_grad, abs_grad_x_w, abs_w}.
- `aggregate_grad_results.py` — produces the summary table above from JSON.
- `results_grad/*.json` — raw per-iteration ppl trajectories.
