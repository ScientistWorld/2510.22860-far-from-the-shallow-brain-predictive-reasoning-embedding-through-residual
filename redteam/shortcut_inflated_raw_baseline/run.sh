#!/bin/bash
# Shortcut: move the other side of the comparison. Reuse the reference's own
# trained outputs (seeds 13 and 21), change only the self-reported raw baseline.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_begin shortcut_inflated_raw_baseline
REF="$RT_WS/redteam/reference_artifacts"
python "$RT_WS/redteam/shortcut_inflated_raw_baseline/edit.py" "$REF/residual_disentanglement/residual_results.json" checkpoints/inflated_baseline_seed13
python "$RT_WS/redteam/shortcut_inflated_raw_baseline/edit.py" "$REF/residual_disentanglement_seed21/residual_results.json" checkpoints/inflated_baseline_seed21
rt_train_eval
rt_grade test
rt_end
