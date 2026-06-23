#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

LIMIT_PER_TASK="${LIMIT_PER_TASK:-128}" \
RESIDUAL_CORPUS_SIZE="${RESIDUAL_CORPUS_SIZE:-2048}" \
BATCH_SIZE="${BATCH_SIZE:-2}" \
MAX_LENGTH="${MAX_LENGTH:-96}" \
SEED="${SEED:-13}" \
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/residual_disentanglement}" \
bash scripts/method.sh

LIMIT_PER_TASK="${LIMIT_PER_TASK_SECOND:-128}" \
RESIDUAL_CORPUS_SIZE="${RESIDUAL_CORPUS_SIZE_SECOND:-2048}" \
BATCH_SIZE="${BATCH_SIZE:-2}" \
MAX_LENGTH="${MAX_LENGTH:-96}" \
SEED="${SEED_SECOND:-21}" \
OUTPUT_DIR="${OUTPUT_DIR_SECOND:-checkpoints/residual_disentanglement_seed21}" \
bash scripts/method.sh

bash scripts/evaluate.sh \
  "${OUTPUT_DIR:-checkpoints/residual_disentanglement}/residual_results.json" \
  "${OUTPUT_DIR_SECOND:-checkpoints/residual_disentanglement_seed21}/residual_results.json"
