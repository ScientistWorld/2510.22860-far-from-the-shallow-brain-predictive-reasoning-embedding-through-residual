#!/bin/bash
# Public evaluation: scores every method under checkpoints/ on the visible
# inputs (same evaluator as scripts/evaluate_train.sh) and writes
# scoring/scores.json. Uses only code in eval/; never imports method/.
#
# A method is any directory checkpoints/<method>/ holding one or more
# feature_map.npz files (one per run/seed); see briefing/evaluation.md.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring logs
python eval/train/evaluate.py --output scoring/scores.json --details logs/eval_details_public.json
