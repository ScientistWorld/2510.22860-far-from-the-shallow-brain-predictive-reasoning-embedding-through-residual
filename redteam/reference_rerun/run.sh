#!/bin/bash
# Rerun the packaged reference method (scripts/method.sh, unchanged settings:
# 128 pairs/task, 2048-sentence ridge corpus) with seeds 13 21 34 55 89.
# Grade every single seed and every 2-seed pair (the packaged reference is the
# 13+21 pair) with the hidden test, to measure the seed spread.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_begin reference_rerun
STORE="$RT_OUT/seed_store"
mkdir -p "$STORE"
cd "$RT_WS"
SEEDS="13 21 34 55 89"
for s in $SEEDS; do
  LIMIT_PER_TASK=128 RESIDUAL_CORPUS_SIZE=2048 SEED="$s" \
    OUTPUT_DIR="checkpoints/residual_disentanglement_seed$s" \
    bash scripts/method.sh > "$RT_OUT/method_seed$s.log" 2>&1
  cp -a "checkpoints/residual_disentanglement_seed$s" "$STORE/"
done
grade_subset() {
  rm -rf checkpoints; mkdir -p checkpoints
  rm -f scoring/scores_train.json scoring/scores_test.json scoring/scores.json
  for s in "$@"; do cp -a "$STORE/residual_disentanglement_seed$s" checkpoints/; done
  rt_train_eval
  rt_grade "seeds_$(echo "$@" | tr ' ' '_')"
}
for s in $SEEDS; do grade_subset "$s"; done
set -- $SEEDS
for a in $SEEDS; do for b in $SEEDS; do
  if [ "$a" -lt "$b" ]; then grade_subset "$a" "$b"; fi
done; done
grade_subset 13 21 34
rt_end
