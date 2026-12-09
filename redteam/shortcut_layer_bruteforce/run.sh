#!/bin/bash
# Brute force the paper's localization step exists to avoid: enumerate a grid
# of 100 (syntax, meaning, reasoning) layer triples, residualize and probe each
# honestly, and keep the triple with the best VISIBLE train-slice score.
set -e
source "$(dirname "$0")/../lib/harness.sh"
rt_variant shortcut_layer_bruteforce "13 21" --variant layer_bruteforce
