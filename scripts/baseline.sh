#!/bin/bash
# Baseline: the raw (non-disentangled) hidden states at the same layers the
# paper's method selected for a seed, i.e. no lower-level information removed.
# This is the "hidden states" side of the paper's Fig. 2.
#
# Usage:
#   SEED=13 bash scripts/baseline.sh    (needs the method run for that seed)

set -e

cd "$(dirname "$0")/.."

SEED="${SEED:-13}"
python method/residual_disentanglement.py \
  --model-path data/downloads/Qwen3-1.7B \
  --output-dir "checkpoints/raw_hidden_states/seed${SEED}" \
  --layers-from "checkpoints/residual_disentanglement/seed${SEED}" \
  --residualize none \
  --seed "$SEED"
