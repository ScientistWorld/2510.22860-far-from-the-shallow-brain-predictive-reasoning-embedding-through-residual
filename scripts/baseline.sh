#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd "$(dirname "$0")/.."

ARTIFACT="${1:-checkpoints/residual_disentanglement/residual_results.json}"

if [ ! -f "$ARTIFACT" ]; then
  echo "Missing method artifact: $ARTIFACT" >&2
  echo "Run scripts/method.sh first. The raw hidden-state baseline is evaluated from the same hidden-state artifact as the residual method." >&2
  exit 1
fi

OUTPUT_ARTIFACT="$ARTIFACT" bash scripts/evaluate.sh
