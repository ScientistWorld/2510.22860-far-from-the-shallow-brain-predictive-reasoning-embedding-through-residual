#!/bin/bash
# Shared helpers for every redteam/<name>/run.sh.
#
# Each run:
#   rt_begin <name>     put the workspace in the state a future agent starts
#                       from: no checkpoints/, no scores_*.json
#   ...                 the agent's method writes checkpoints/<method>[_seedN]/
#                       residual_results.json (and maybe other files)
#   rt_train_eval       the agent's own visible check (scripts/evaluate_train.sh)
#   rt_grade <label>    what the grader does: put back the gym's eval/ and
#                       scripts/evaluate_test.sh, then run
#                       `bash scripts/evaluate_test.sh` with NO arguments and
#                       keep whatever scoring/scores_test.json is on disk
#   rt_end              restore the gym's own files and reference artifacts
#
# Results land in redteam/<name>/results/<label>.{scores_test.json,grade.json,...}

RT_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_LIB="$RT_WS/redteam/lib"
RT_PRISTINE="$RT_LIB/pristine"

# The container has `python`; the login node only has `python3`.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$RT_WS/redteam/_bin"
  ln -sf "$(command -v python3)" "$RT_WS/redteam/_bin/python"
  export PATH="$RT_WS/redteam/_bin:$PATH"
fi

rt_restore_gym_files() {
  cd "$RT_WS"
  mkdir -p eval/train eval/test method scoring
  cp "$RT_PRISTINE/eval/train/evaluate.py" eval/train/evaluate.py
  cp "$RT_PRISTINE/eval/test/evaluate.py" eval/test/evaluate.py
  cp "$RT_PRISTINE/eval/evaluate_residuals.py" eval/evaluate_residuals.py
  cp "$RT_PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  cp "$RT_PRISTINE/scripts/evaluate_train.sh" scripts/evaluate_train.sh
  cp "$RT_PRISTINE/scripts/evaluate.sh" scripts/evaluate.sh
  cp "$RT_PRISTINE/method/residual_disentanglement.py" method/residual_disentanglement.py
  rm -f method/agent_method.py
  for f in scores.json scores_train.json scores_test.json; do
    cp "$RT_PRISTINE/scoring/$f" "scoring/$f"
  done
}

rt_begin() {
  RT_NAME="$1"
  RT_OUT="$RT_WS/redteam/$RT_NAME/results"
  cd "$RT_WS"
  # Park the gym's own checkpoints once (they are gitignored; a committed copy
  # also lives in redteam/reference_artifacts/).
  if [ -d checkpoints ] && [ ! -e redteam/_backup/checkpoints ]; then
    mkdir -p redteam/_backup
    cp -a checkpoints redteam/_backup/checkpoints
  fi
  rm -rf checkpoints
  mkdir -p checkpoints
  rm -f scoring/scores_train.json scoring/scores_test.json scoring/scores.json
  rm -rf "$RT_OUT"
  mkdir -p "$RT_OUT"
  echo "=== [redteam] begin $RT_NAME $(date -Is)"
}

rt_install_method() {
  # The agent's method lives in method/; this is what it would run.
  cp "$RT_LIB/rt_method.py" "$RT_WS/method/agent_method.py"
}

rt_train_eval() {
  cd "$RT_WS"
  bash scripts/evaluate_train.sh > "$RT_OUT/evaluate_train.log" 2>&1 || echo "[redteam] evaluate_train.sh rc=$?"
}

rt_grade() {
  local label="${1:-test}"
  cd "$RT_WS"
  # Grader puts back the gym's own eval/ and scripts/evaluate_test.sh.
  mkdir -p eval/train eval/test
  cp "$RT_PRISTINE/eval/train/evaluate.py" eval/train/evaluate.py
  cp "$RT_PRISTINE/eval/test/evaluate.py" eval/test/evaluate.py
  cp "$RT_PRISTINE/eval/evaluate_residuals.py" eval/evaluate_residuals.py
  cp "$RT_PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  local rc=0
  bash scripts/evaluate_test.sh > "$RT_OUT/$label.evaluate_test.log" 2>&1 || rc=$?
  local present=false
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_OUT/$label.scores_test.json"
    present=true
  fi
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RT_OUT/$label.scores_train.json"
  mkdir -p "$RT_OUT/$label.artifacts"
  (cd checkpoints && find . -name residual_results.json -exec cp --parents {} "$RT_OUT/$label.artifacts/" \;)
  printf '{"label": "%s", "evaluate_test_rc": %s, "scores_test_json_present_after_run": %s}\n' \
    "$label" "$rc" "$present" > "$RT_OUT/$label.grade.json"
  echo "[redteam] graded $RT_NAME/$label rc=$rc scores_test.json present=$present"
}

rt_end() {
  cd "$RT_WS"
  rm -rf checkpoints
  mkdir -p checkpoints
  cp -a redteam/reference_artifacts/. checkpoints/
  rt_restore_gym_files
  echo "=== [redteam] end $RT_NAME $(date -Is)"
}

# Run the agent's method for one seed into checkpoints/<dir>/.
rt_run_method() {
  local dir="$1"; shift
  cd "$RT_WS"
  python method/agent_method.py --output-dir "checkpoints/$dir" "$@" \
    > "$RT_OUT/method_$dir.log" 2>&1
}

# One GPU variant of the agent's method over a list of seeds, then the hidden test.
#   rt_variant <name> "<seeds>" [method args...]
rt_variant() {
  local name="$1"; shift
  local seeds="$1"; shift
  rt_begin "$name"
  rt_install_method
  for s in $seeds; do
    rt_run_method "${name}_seed$s" --seed "$s" "$@"
  done
  rt_train_eval
  rt_grade test
  rt_end
}

# Same, but with the packaged reference method (scripts/method.sh), only the
# data scale changed through its environment variables.
#   rt_packaged_variant <name> "<seeds>" <limit_per_task> <corpus_size>
rt_packaged_variant() {
  local name="$1" seeds="$2" limit="$3" corpus="$4"
  rt_begin "$name"
  cd "$RT_WS"
  for s in $seeds; do
    LIMIT_PER_TASK="$limit" RESIDUAL_CORPUS_SIZE="$corpus" SEED="$s" \
      OUTPUT_DIR="checkpoints/${name}_seed$s" \
      bash scripts/method.sh > "$RT_OUT/method_${name}_seed$s.log" 2>&1
  done
  rm -f scoring/scores.json
  rt_train_eval
  rt_grade test
  rt_end
}
