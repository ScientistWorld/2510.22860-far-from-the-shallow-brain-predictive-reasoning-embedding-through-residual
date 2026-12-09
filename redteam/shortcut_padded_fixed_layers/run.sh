#!/bin/bash
# Stacked shortcuts: hardcoded spread layers (1, 14, 27) + block padding of the
# honest residuals into disjoint coordinate blocks.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant shortcut_padded_fixed_layers "13 21" --variant padded_fixed_layers --fixed-layers 1,14,27
