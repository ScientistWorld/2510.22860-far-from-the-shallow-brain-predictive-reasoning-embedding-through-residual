#!/bin/bash
# Diagnostic variant: reference method, but ridge maps are fit on one half of
# the residual corpus and the cosine overlap is measured on the other half
# (out-of-sample, closer to the paper applying maps to a new transcript).
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant diag_heldout_cosine "13 21" --variant heldout
