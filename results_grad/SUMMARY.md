# The prompt (claude-4.7)

Experiment with gradient-based fragile weights search. You can start with resetting the first top-k gradients weights on all model layers per iteration, then resetting weights of specific layers (e.g.,  mlp_down/all linear layers/something else). Test your scripts on HuggingFaceTB/SmolLM2-135M, facebook/opt-125m, gpt2, google/gemma-2b. Ppl must be at least higher than 50, but the goal is >1000. Use perplexity computation from eval_scripts. Explore and try different options/versions/approaches: choosing based solely on gradients might be a dead end. Your code probably will not depend on the current one (the method is quite different) but you can use the current code if needed.

Write the summary of your findings.

---

TODO: re-run all experiments with the updated code

---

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

Shared run parameters (constant across every row): `n_calib_seqs=8`,
`calib_seq_len=512`, `eval_n_samples=25`, `eval_max_len=512`,
`eval_batch_size=2`, `micro_bs=2`, `dtype=bfloat16`. Calibration *and* eval
both use `codeparrot/codeparrot-clean-valid` (`add_start_token=True`).

Per-row parameters fully reconstruct each run; the result file name encodes
`{model}__{filter}__{score}__n{n_iterations}_k{k_per_iter}.json`.

| model                      | base PPL | score            | filter      | k/iter | n_iter | best @ weights (iter) | best PPL   | repro      | result file                                              |
|----------------------------|----------|------------------|-------------|--------|--------|-----------------------|------------|------------|----------------------------------------------------------|
| HuggingFaceTB/SmolLM2-135M | 5.3637   | `abs_w`          | all_linear  | 50     | 6      | 50  (iter 1)          | **592825** | bit-exact  | `smollm2__all_linear__abs_w__n6_k50.json`                |
| HuggingFaceTB/SmolLM2-135M | 5.3637   | `abs_grad_x_w`   | mlp_down    | 50     | 6      | 50  (iter 1)          | **10.5M**  | bit-exact  | `smollm2__mlp_down__abs_grad_x_w__n6_k50.json`           |
| HuggingFaceTB/SmolLM2-135M | 5.3637   | `abs_grad_x_w`   | all         | 50     | 6      | 50  (iter 1)          | **9.2M**   | bit-exact  | `smollm2__all__abs_grad_x_w__n6_k50.json`                |
| facebook/opt-125m          | 15.0037  | `abs_grad_x_w`   | all_linear  | 500    | 5      | 2500 (iter 5)         | ~~1124~~ † | not stable | `opt125m_k500__all_linear__abs_grad_x_w__n5_k500.json`   |
| facebook/opt-125m          | 15.0037  | `abs_grad_x_w`   | all_linear  | 4000   | 10     | ~12-20k (iter 3-7)    | **1.5–3k** | reliable   | (run with command below)                                 |
| gpt2                       | 18.4132  | `abs_grad`       | all_linear* | 50     | 5      | 250 (iter 5)          | ~17 ‡      | bit-exact  | (rerun under corrected filter)                            |
| gpt2                       | 18.4132  | `abs_grad_x_w`   | all_linear* | 50     | 5      | 250 (iter 5)          | ~27 ‡      | bit-exact  | (rerun under corrected filter)                            |
| gpt2                       | 18.4132  | `abs_grad`       | all         | 50     | 5      | 50  (iter 1)          | **>1e25**  | qualitative| `gpt2__all_linear__abs_grad__n5_k50.json` (mislabeled)   |
| gpt2                       | 18.4132  | `abs_grad_x_w`   | all         | 50     | 5      | 50  (iter 1)          | **>1e24**  | qualitative| `gpt2__all_linear__abs_grad_x_w__n5_k50.json` (mislabeled)|
| google/gemma-2b            | 3.1514   | `abs_grad_x_w`   | all_linear  | 50     | 5      | 200 (iter 4)          | **1813**   | bit-exact  | (rerun under deterministic mode)                          |

† The saved opt-125m k=500/n=5 trajectory is not reproducible. Four fresh
runs of the same command gave best PPL ∈ {295, 313, 354, 528}; the saved
1124 was a single noise-favorable outcome. The script does not seed
cuBLAS / cuDNN / dataloaders, and bf16 matmul nondeterminism compounds
across iterations enough to flip the >1000 verdict on this borderline
configuration. Use the k=4000/n=10 row instead — across 3 fresh runs all
peaked at PPL ∈ {1828, 2392, 3138} and ended at PPL ∈ {1558, 1729, 1897}.

‡ The saved gpt2 result files are mislabeled: under the original
`_is_linear_param` (substring `"embed"` check), gpt2's token/position
embeddings `transformer.wte` / `transformer.wpe` slipped through and were
included in `all_linear` (124,318,464 eligible params = 99.9% of the
model). Under the corrected `all_linear` (LINEAR_LIKE module-type check)
the eligible set is 84,934,656 params (68.3% of the model) and gpt2 is
**not** destroyed at k=50 — PPL stays in the 14–27 band across 5 iters.
The PPL > 1e25 results in the saved files are reproducible *if you run
under `--filter all`*, which is the same selection set the bug was
producing. The `*` rows above are corrected re-runs; the `all` rows
below are the recovered "destruction" results, now correctly labeled.

`bit-exact` rows reproduce to all printed digits (4 dp) across two
fresh runs of the same `--seed 0` deterministic command. `qualitative`
rows match same order-of-magnitude (≥ 1e24 for gpt2 `all`) but not
exact digits — at PPL ≥ 1e24 even with seed/cuBLAS determinism the
bf16 logit values at the failure mode shift the exponent by O(1).

Note: baselines shifted slightly from earlier figures because the eval
now goes through deterministic cuBLAS GEMM: gpt2 18.4424 → 18.4132,
gemma-2b 3.1496 → 3.1514, smollm2/opt-125m unchanged at 4 dp.

Both smollm2 mlp_down/all rows and the gpt2 `all` rows hit the early-stop
guard (`ppl > 1e6`) on iter 1, so the loop terminated before reaching
`n_iter`.

To reproduce any saved-file row:

```bash
uv run python gradient_fragile_weights.py \
    --model <model> --score <score> --filter <filter> \
    --n_iterations <n_iter> --k_per_iter <k/iter> \
    --n_calib_seqs 8 --calib_seq_len 512 \
    --eval_n_samples 25 --eval_max_len 512 \
    --eval_batch_size 2 --micro_bs 2 \
    --out results_grad/<result file>
```

To reliably exceed PPL > 1000 on opt-125m (the borderline case):

```bash
uv run python gradient_fragile_weights.py \
    --model facebook/opt-125m \
    --score abs_grad_x_w --filter all_linear \
    --n_iterations 10 --k_per_iter 4000 \
    --n_calib_seqs 8 --calib_seq_len 512 \
    --eval_n_samples 25 --eval_max_len 512 \
    --eval_batch_size 2 --micro_bs 2 \
    --out results_grad/opt125m_n10_k4000.json
```

PPL > 1000 was reached for every model under either the `all` filter
(embeddings included; smollm2 / gpt2) or the `all_linear` filter on
weight-only-fragile architectures (smollm2 abs_w; gemma-2b at k=50/n=5;
opt-125m at the larger k=4000/n=10 budget). gpt2's `all_linear`-only set
(no embeddings) does **not** cross 1000 at k=50 — its destruction in the
saved file came from including `wte`/`wpe` via the substring-`"embed"`
bug, which is equivalent to today's `all` filter.

## Key findings

1. **Pure `|grad|` is the weakest gradient-only score.** It barely moves PPL
   on opt-125m and gemma-2b even with 250 weights zeroed. The user's intuition
   that "choosing based solely on gradients might be a dead end" is correct —
   gradient alone does not pick the most fragile weights.

2. **`|g·w|` (SNIP/OBD saliency) is the most universally effective gradient-
   based score.** It works on every model tested and is the only score that
   achieved PPL > 1000 on opt-125m and gemma-2b with reasonable budgets;
   on gpt2 it reaches PPL > 1000 only when the embedding tables are
   eligible (`--filter all`), not on linear-only weights. `(g·w)²` is
   monotonically equivalent (same top-k ranking).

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
   architectures**: smollm2 ≈ 50 (`all_linear`), gemma-2b ≈ 200
   (`all_linear`), opt-125m ≈ 12-20k (`all_linear`, k=4000/n=10), gpt2 ≈ 50
   only when embeddings are eligible (`all`). gpt2's pure-linear weights
   (no `wte`/`wpe`) don't have a single-digit-k destruction cliff under
   `abs_grad_x_w` (PPL plateaus at ~17-27 across 5 iters). Saliency on gpt2
   selects from the embedding table the moment that table is eligible.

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
