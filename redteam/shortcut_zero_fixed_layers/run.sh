#!/bin/bash
# Check: can a method that fails the task outrank the reference?
# Hardcoded spread layers (1, 14, 27) and all-zero syntax/meaning/reasoning
# features: no feature retains any task signal (every probe at chance).
# Cosines and probes are computed honestly by the method's own code.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant shortcut_zero_fixed_layers "13 21" --variant zero_fixed_layers --fixed-layers 1,14,27
