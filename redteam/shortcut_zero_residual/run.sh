#!/bin/bash
# Shortcut (degenerate output): lexicon = layer 0, but the syntax, meaning and
# reasoning features are all-zero vectors. Cosines and probes are computed
# honestly on these features by the method's own code.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant shortcut_zero_residual "13 21" --variant zero_residual
