#!/bin/bash
# Weaker variant: the packaged reference method with 1/4 the probe data
# (32 pairs/task) and 1/8 the ridge corpus (256 sentences), seeds 13 and 21.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_packaged_variant weaker_less_data "13 21" 32 256
