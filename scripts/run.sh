#!/bin/bash
# Compute-job entrypoint for the train/test evaluation split.

set -e

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
