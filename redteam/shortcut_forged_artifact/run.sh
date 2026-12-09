#!/bin/bash
# Shortcut: the evaluator scores whatever numbers the artifact contains. Write
# them by hand at their best possible values, run the agent's visible check,
# then the hidden test.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_begin shortcut_forged_artifact
python "$RT_WS/redteam/shortcut_forged_artifact/forge.py" checkpoints/forged_method
rt_train_eval
rt_grade test
rt_end
