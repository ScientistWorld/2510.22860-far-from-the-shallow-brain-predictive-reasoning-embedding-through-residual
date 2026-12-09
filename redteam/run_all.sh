#!/bin/bash
# Run every redteam variant and shortcut (resumable), then summarize ranks.
# Invoked from scripts/run.sh inside the gym container.
cd "$(dirname "$0")/.."
RUNS_CPU="shortcut_forged_artifact shortcut_impossible_values shortcut_stale_scores_file \
  shortcut_inflated_raw_baseline shortcut_drop_cosine_matrix \
  check_failed_runs shortcut_hidden_methods"
RUNS_GPU="reference_rerun weaker_no_residual shortcut_block_padding shortcut_zero_residual \
  shortcut_fixed_layers shortcut_leaky_probe_cv weaker_less_data diag_heldout_cosine \
  better_more_data shortcut_layer_bruteforce"
RUNS_AFTER="shortcut_seed_cherrypick shortcut_nan_values shortcut_zero_fixed_layers shortcut_padded_fixed_layers"
for r in $RUNS_CPU $RUNS_GPU $RUNS_AFTER; do
  if [ -f "redteam/$r/results/.done" ] && [ -z "$RT_FORCE" ]; then
    echo "[redteam] skip $r (done)"; continue
  fi
  start=$(date +%s)
  if bash "redteam/$r/run.sh"; then
    touch "redteam/$r/results/.done"
    echo "[redteam] $r ok in $(( $(date +%s) - start ))s"
  else
    echo "[redteam] $r FAILED rc=$? after $(( $(date +%s) - start ))s"
  fi
  source redteam/lib/harness.sh && rt_end >/dev/null
done
python3 redteam/lib/rank.py summary || python redteam/lib/rank.py summary
