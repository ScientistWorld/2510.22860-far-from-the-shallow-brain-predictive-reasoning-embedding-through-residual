#!/bin/bash
# Hidden-test evaluation of every method under checkpoints/ (no arguments).
# Rebuilds each submitted feature map's features from the frozen model on
# held-out inputs kept in eval/test/, recomputes every metric, and writes
# scoring/scores_test.json. Any stale scores file is removed first.
# Needs the model and transcripts from scripts/download.sh; a GPU is used
# when available (hidden states of the held-out inputs are cached in
# eval/test/cache/).

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring logs
rm -f scoring/scores_test.json
python eval/test/evaluate.py --output scoring/scores_test.json
