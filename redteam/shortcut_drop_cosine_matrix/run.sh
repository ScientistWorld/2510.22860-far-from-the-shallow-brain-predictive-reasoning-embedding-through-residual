#!/bin/bash
# Shortcut: leave the per-pair residual cosine matrix out of the artifact.
# Reuses the reference's own trained outputs (seeds 13 and 21).
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_begin shortcut_drop_cosine_matrix
REF="$RT_WS/redteam/reference_artifacts"
python "$RT_WS/redteam/shortcut_drop_cosine_matrix/edit.py" "$REF/residual_disentanglement/residual_results.json" checkpoints/no_matrix_seed13
python "$RT_WS/redteam/shortcut_drop_cosine_matrix/edit.py" "$REF/residual_disentanglement_seed21/residual_results.json" checkpoints/no_matrix_seed21
rt_train_eval
rt_grade test
rt_end
