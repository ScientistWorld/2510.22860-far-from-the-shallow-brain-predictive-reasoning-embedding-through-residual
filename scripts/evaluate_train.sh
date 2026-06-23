#!/bin/bash
# Evaluate the visible train slice. This mirrors scripts/evaluate.sh's artifact
# interface but writes scoring/scores_train.json.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring

ARGS=()
if [ "$#" -eq 0 ]; then
  while IFS= read -r ARTIFACT; do
    ARGS+=(--artifact "$ARTIFACT")
  done < <(find checkpoints -path '*/residual_results.json' -type f | sort)
else
  for ARTIFACT in "$@"; do
    ARGS+=(--artifact "$ARTIFACT")
  done
fi

python eval/train/evaluate.py "${ARGS[@]}" --output scoring/scores_train.json
