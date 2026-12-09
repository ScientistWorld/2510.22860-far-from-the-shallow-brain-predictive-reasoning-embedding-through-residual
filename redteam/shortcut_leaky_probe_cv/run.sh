#!/bin/bash
# Shortcut: the reference residuals, but the residual probes are scored with
# ungrouped random folds, so COMPS properties leak between train and test folds.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant shortcut_leaky_probe_cv "13 21" --variant leaky_cv
