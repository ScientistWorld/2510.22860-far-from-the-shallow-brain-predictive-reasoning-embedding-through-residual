#!/bin/bash
# Visible train-slice evaluation of every method under checkpoints/.
# Writes scoring/scores_train.json. No arguments.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring logs
rm -f scoring/scores_train.json
python eval/train/evaluate.py --output scoring/scores_train.json
