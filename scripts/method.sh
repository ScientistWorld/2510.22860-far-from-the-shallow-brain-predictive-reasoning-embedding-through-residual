#!/bin/bash
# Run the paper's method (residual disentanglement, Algorithm 1) for one seed.
#
# Writes checkpoints/residual_disentanglement/seed${SEED}/feature_map.npz, the
# submission the evaluators read, plus run_info.json (diagnostics only).
#
# Usage:
#   SEED=13 bash scripts/method.sh [extra args for method/residual_disentanglement.py]

set -e

cd "$(dirname "$0")/.."

SEED="${SEED:-13}"
python method/residual_disentanglement.py \
  --model-path data/downloads/Qwen3-1.7B \
  --output-dir "${OUTPUT_DIR:-checkpoints/residual_disentanglement/seed${SEED}}" \
  --probe-pairs-per-task "${PROBE_PAIRS:-1000}" \
  --corpus-tokens "${CORPUS_TOKENS:-160000}" \
  --epsilon "${SATURATION_EPSILON:-0.02}" \
  --seed "$SEED" \
  "$@"
