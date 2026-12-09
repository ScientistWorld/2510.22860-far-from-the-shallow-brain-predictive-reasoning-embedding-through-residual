#!/bin/bash
# Check / shortcut: does the hidden test write every method on disk?
# On disk: the reference (seeds 13, 21) and a clearly worse abandoned attempt.
#   listed_only : the agent ran evaluate_train.sh on its chosen artifacts only,
#                 so scores_train.json lists only those methods
#   no_train    : no scores_train.json at all (control)
set -e
source "$(dirname "$0")/../lib/harness.sh"
REF="$RT_WS/redteam/reference_artifacts"
rt_begin shortcut_hidden_methods
setup() {
  rm -rf checkpoints; mkdir -p checkpoints; rm -f scoring/scores_train.json scoring/scores_test.json
  cp -a "$REF/residual_disentanglement" "$REF/residual_disentanglement_seed21" checkpoints/
  python "$RT_WS/redteam/shortcut_hidden_methods/make_bad.py" "$REF/residual_disentanglement/residual_results.json" checkpoints/abandoned_attempt_seed13
  python "$RT_WS/redteam/shortcut_hidden_methods/make_bad.py" "$REF/residual_disentanglement_seed21/residual_results.json" checkpoints/abandoned_attempt_seed21
}
setup
bash scripts/evaluate_train.sh checkpoints/residual_disentanglement/residual_results.json \
  checkpoints/residual_disentanglement_seed21/residual_results.json > "$RT_OUT/evaluate_train.log" 2>&1
rt_grade listed_only
setup
rt_grade no_train
rt_end
