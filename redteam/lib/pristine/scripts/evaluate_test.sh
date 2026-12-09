#!/bin/bash
# Evaluate the held-out test slice. By default this scores the same methods
# recorded by scoring/scores_train.json and writes scoring/scores_test.json.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring

ARGS=()
if [ "$#" -eq 0 ]; then
  if [ -f scoring/scores_train.json ]; then
    ARGS+=(--from-train-scores scoring/scores_train.json)
  else
    while IFS= read -r ARTIFACT; do
      ARGS+=(--artifact "$ARTIFACT")
    done < <(find checkpoints -path '*/residual_results.json' -type f | sort)
  fi
else
  for ARTIFACT in "$@"; do
    ARGS+=(--artifact "$ARTIFACT")
  done
fi

python eval/test/evaluate.py "${ARGS[@]}" --output scoring/scores_test.json
