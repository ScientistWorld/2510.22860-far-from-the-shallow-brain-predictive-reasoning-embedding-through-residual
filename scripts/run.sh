#!/bin/bash
# Compute-job entrypoint: reproduce the reference end to end.
#
# 1. The paper's method (residual disentanglement, Algorithm 1) on Qwen3-1.7B
#    for five seeds; each writes checkpoints/residual_disentanglement/seed*/
#    feature_map.npz (seeds change the probe sample and the 160k-token
#    This American Life episode sample).
# 2. The no-argument evaluators, which score every method under checkpoints/:
#    scoring/scores_train.json (visible slice), scoring/scores_test.json
#    (hidden slice) and scoring/scores.json (public = visible slice).
#
# The raw-hidden-state baseline is `SEED=<s> bash scripts/baseline.sh`; the
# hardening audit (variants, shortcuts, brute force) is
# `bash redteam/hardening/audit_job.sh full`.

set -e

cd "$(dirname "$0")/.."

for SEED in 13 21 34 55 89; do
  SEED=$SEED bash scripts/method.sh
done

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
