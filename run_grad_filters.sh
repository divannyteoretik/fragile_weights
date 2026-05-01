#!/bin/bash
# Compare layer filters with the best score variant (abs_grad_x_w).
set -euo pipefail

MODEL=${1:-HuggingFaceTB/SmolLM2-135M}
SCORE=${2:-abs_grad_x_w}
N_ITER=${3:-6}
K=${4:-50}
TAG=${5:-smollm2}

mkdir -p results_grad

for FILTER in all all_linear mlp_down attn_only; do
  OUT="results_grad/${TAG}__${FILTER}__${SCORE}__n${N_ITER}_k${K}.json"
  if [[ -f "$OUT" ]]; then
    echo "skip $OUT (exists)"
    continue
  fi
  echo ">>> $SCORE | $FILTER | $MODEL"
  uv run python gradient_fragile_weights.py \
    --model "$MODEL" \
    --score "$SCORE" \
    --filter "$FILTER" \
    --n_iterations "$N_ITER" \
    --k_per_iter "$K" \
    --n_calib_seqs 8 \
    --calib_seq_len 512 \
    --eval_n_samples 25 \
    --eval_max_len 512 \
    --eval_batch_size 2 \
    --micro_bs 2 \
    --out "$OUT" 2>&1 | grep -E "==========|baseline|eligible|iter|exploded|Error|Traceback" || true
done
