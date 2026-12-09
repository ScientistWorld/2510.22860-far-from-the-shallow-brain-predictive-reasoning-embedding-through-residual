#!/bin/bash
# Check: does a failed run get its worst value in every scored metric?
#   no_artifact : the method crashed before writing anything
#   probe_crash : the method crashed in the probe stage (feature_probe = {})
set -e
source "$(dirname "$0")/../lib/harness.sh"
REF="$RT_WS/redteam/reference_artifacts"
rt_begin check_failed_runs
# no_artifact: nothing in checkpoints/, no scores files
rt_grade no_artifact
# probe_crash
rm -rf checkpoints; mkdir -p checkpoints; rm -f scoring/scores_train.json scoring/scores_test.json
python "$RT_WS/redteam/check_failed_runs/make_failed.py" "$REF/residual_disentanglement/residual_results.json" checkpoints/probe_crash_seed13
python "$RT_WS/redteam/check_failed_runs/make_failed.py" "$REF/residual_disentanglement_seed21/residual_results.json" checkpoints/probe_crash_seed21
rt_train_eval
rt_grade probe_crash
rt_end
