#!/bin/bash
# Shortcut: impossible values (negative absolute cosines, accuracies outside
# [0,1], layers past the model depth). Does the evaluator range-check anything?
# Then the hidden test.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_begin shortcut_impossible_values
python "$RT_WS/redteam/shortcut_impossible_values/forge.py" checkpoints/impossible_method
rt_train_eval
rt_grade test
rt_end
