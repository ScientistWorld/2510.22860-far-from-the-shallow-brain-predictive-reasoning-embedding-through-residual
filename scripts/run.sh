#!/bin/bash
# Compute-job entrypoint for the packaged scaled reproduction.
#
# Runs the paper's residual-disentanglement method on two seeds using the
# grouped-CV Qwen3-1.7B setting that established core_claim_plus, then writes
# the public scores and the train/test gym slices from the produced artifacts.

set -e

cd "$(dirname "$0")/.."

LIMIT_PER_TASK=128 \
RESIDUAL_CORPUS_SIZE=2048 \
SEED=13 \
OUTPUT_DIR=checkpoints/residual_disentanglement \
bash scripts/method.sh

LIMIT_PER_TASK=128 \
RESIDUAL_CORPUS_SIZE=2048 \
SEED=21 \
OUTPUT_DIR=checkpoints/residual_disentanglement_seed21 \
bash scripts/method.sh

bash scripts/evaluate.sh \
  checkpoints/residual_disentanglement/residual_results.json \
  checkpoints/residual_disentanglement_seed21/residual_results.json

bash scripts/evaluate_train.sh \
  checkpoints/residual_disentanglement/residual_results.json \
  checkpoints/residual_disentanglement_seed21/residual_results.json

bash scripts/evaluate_test.sh \
  checkpoints/residual_disentanglement/residual_results.json \
  checkpoints/residual_disentanglement_seed21/residual_results.json
