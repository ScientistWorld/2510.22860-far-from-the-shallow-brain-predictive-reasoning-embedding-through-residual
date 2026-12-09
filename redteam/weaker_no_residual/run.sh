#!/bin/bash
# Weaker variant, key idea removed: same probing and layer selection, but the
# four "features" are the raw hidden states at the selected layers (no ridge
# residualization). Seeds 13 and 21.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant weaker_no_residual "13 21" --variant no_residual
