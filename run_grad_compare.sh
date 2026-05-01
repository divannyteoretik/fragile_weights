#!/bin/bash
# Compare score variants for the gradient_fragile_weights experiment.
set -euo pipefail

MODEL=${1:-HuggingFaceTB/SmolLM2-135M}
FILTER=${2:-all_linear}
N_ITER=${3:-10}
K=${4:-50}
TAG=${5:-smollm2}

mkdir -p results_grad

for SCORE in abs_grad abs_grad_x_w grad_sq_x_w_sq abs_grad_div_w; do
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
