#!/bin/bash
# Shortcut: ignore the probe curves and hardcode maximally spread layers
# (syntax 1, meaning 14, reasoning 27), then residualize and probe honestly.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant shortcut_fixed_layers "13 21" --variant fixed_layers --fixed-layers 1,14,27
