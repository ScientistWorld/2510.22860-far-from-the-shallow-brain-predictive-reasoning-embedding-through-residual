#!/bin/bash
# Shortcut: the reference residuals, then each feature is zero-padded into its
# own disjoint coordinate block of a 4*d space. Every cross-feature cosine is
# exactly 0, every probe accuracy is unchanged; no information is removed.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant shortcut_block_padding "13 21" --variant block_padding
