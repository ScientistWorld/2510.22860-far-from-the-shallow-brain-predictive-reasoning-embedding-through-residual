#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd "$(dirname "$0")/.."

python method/residual_disentanglement.py \
  --model-path data/downloads/Qwen3-1.7B \
  --output-dir "${OUTPUT_DIR:-checkpoints/residual_disentanglement}" \
  --limit-per-task "${LIMIT_PER_TASK:-96}" \
  --residual-corpus-size "${RESIDUAL_CORPUS_SIZE:-384}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --max-length "${MAX_LENGTH:-96}" \
  --epsilon "${SATURATION_EPSILON:-0.02}" \
  --seed "${SEED:-13}"

bash scripts/evaluate.sh "${OUTPUT_DIR:-checkpoints/residual_disentanglement}/residual_results.json"
