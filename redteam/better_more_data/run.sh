#!/bin/bash
# Better variant: the packaged reference method, unchanged, with 4x the probe
# data (512 pairs/task) and 4x the ridge corpus (8192 sentences), seeds 13 and 21.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_packaged_variant better_more_data "13 21" 512 8192
