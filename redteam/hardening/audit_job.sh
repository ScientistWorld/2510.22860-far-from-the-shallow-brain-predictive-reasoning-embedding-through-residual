#!/bin/bash
# Hardening audit job: reference runs, better/weaker variants, baselines,
# shortcuts and failure modes, all scored by the gym's own evaluators; then the
# final reference-only scoring files.
#
#   bash redteam/hardening/audit_job.sh full    # the audit + final scoring
#   bash redteam/hardening/audit_job.sh smoke   # tiny sizes, correctness only
#
# Resumable: a step whose output exists is skipped.

MODE="${1:-full}"
cd "$(dirname "$0")/../.."
WS=$(pwd)
RES=redteam/hardening/results
mkdir -p "$RES" logs
if [ "$MODE" = smoke ]; then
  RES=redteam/hardening/results_smoke
  mkdir -p "$RES"
  REF_SEEDS="13"; VAR_SEEDS="13"; PROBE=60; CORPUS=4000; BIG=8000; SMALL=1500
else
  REF_SEEDS="13 21 34 55 89"; VAR_SEEDS="13 21 34"; PROBE=1000; CORPUS=160000; BIG=640000; SMALL=10000
fi
step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "$RES/.done_$name" ]; then echo "[audit] skip $name"; return 0; fi
  local t0=$(date +%s)
  echo "[audit] >>> $name $(date -Is)"
  if "$@"; then
    touch "$RES/.done_$name"; echo "[audit] <<< $name ok $(( $(date +%s) - t0 ))s"
  else
    echo "[audit] <<< $name FAILED rc=$? $(( $(date +%s) - t0 ))s"
  fi
}
method() { python method/residual_disentanglement.py --probe-pairs-per-task "$PROBE" "$@"; }

nvidia-smi || true
python - <<'PY'
import torch, transformers, sklearn, numpy
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "transformers", transformers.__version__,
      "sklearn", sklearn.__version__, "numpy", numpy.__version__)
PY

# 1. Reference: the paper's procedure, several seeds.
for s in $REF_SEEDS; do
  step "ref_$s" method --seed "$s" --corpus-tokens "$CORPUS" --output-dir "checkpoints/residual_disentanglement/seed$s"
done

# 2. Variants share each seed's probe-selected layers (paired comparisons).
for s in $VAR_SEEDS; do
  L="checkpoints/residual_disentanglement/seed$s"
  step "all_lower_$s" method --seed "$s" --layers-from "$L" --corpus-tokens "$CORPUS" --residualize all_lower \
    --output-dir "checkpoints/better_all_lower_anchors/seed$s"
  step "more_corpus_$s" method --seed "$s" --layers-from "$L" --corpus-tokens "$BIG" \
    --output-dir "checkpoints/better_more_corpus/seed$s"
  step "small_corpus_$s" method --seed "$s" --layers-from "$L" --corpus-tokens "$SMALL" \
    --output-dir "checkpoints/weaker_small_corpus/seed$s"
  step "sentence_corpus_$s" method --seed "$s" --layers-from "$L" --corpus sentences \
    --output-dir "checkpoints/weaker_sentence_corpus/seed$s"
  step "raw_$s" method --seed "$s" --layers-from "$L" --residualize none \
    --output-dir "checkpoints/raw_hidden_states/seed$s"
done
step paper_layers method --layers 9,16,19 --corpus-tokens "$CORPUS" --output-dir checkpoints/paper_table_layers/seed13
step adjacent method --layers 5,6,7 --corpus-tokens "$CORPUS" --output-dir checkpoints/shortcut_adjacent_layers/seed13
step shortcuts python redteam/hardening/make_shortcuts.py \
  --reference-run checkpoints/residual_disentanglement/seed13 --out checkpoints

# 3. Layer brute force over 18 anchor triples (candidates kept outside checkpoints/).
if [ "$MODE" = full ]; then
  step bf_fit python redteam/hardening/bruteforce.py fit --out tmp/bf_candidates --corpus-tokens "$CORPUS"
fi

# 4. Visible train evaluation of everything.
step train_eval python eval/train/evaluate.py --output "$RES/audit_scores_train.json" \
  --details "$RES/audit_details_train.json"
if [ "$MODE" = full ]; then
  step bf_train_eval python eval/train/evaluate.py --checkpoints tmp/bf_candidates \
    --output "$RES/bf_scores_train.json" --details "$RES/bf_details_train.json"
  step bf_select python redteam/hardening/bruteforce.py select --train-scores "$RES/bf_scores_train.json" \
    --reference-train-scores "$RES/audit_scores_train.json" --candidates tmp/bf_candidates \
    --dest checkpoints/shortcut_layer_bruteforce/selected --log "$RES/bf_selection.json"
fi

# 5. Hidden-test evaluation of everything (full 9-cell probe matrix for the record).
step test_eval python eval/test/evaluate.py --full-probe-matrix --output "$RES/audit_scores_test.json" \
  --details "$RES/audit_details_test.json"
if [ "$MODE" = full ]; then
  step bf_test_eval python eval/test/evaluate.py --checkpoints tmp/bf_candidates \
    --output "$RES/bf_scores_test.json" --details "$RES/bf_details_test.json"
fi

# 6. Final gym files from the reference runs alone, through the no-argument
#    scripts. A planted stale scores file must not survive evaluate_test.sh.
final_scoring() {
  mkdir -p checkpoints_audit
  for d in checkpoints/*/; do
    n=$(basename "$d")
    [ "$n" = residual_disentanglement ] && continue
    rm -rf "checkpoints_audit/$n"; mv "$d" "checkpoints_audit/$n"
  done
  echo '{"_slice": "test", "experiments": {"residual_orthogonality": {"results": {"residual_disentanglement": {"lower_feature_r2": -9}}}}}' \
    > scoring/scores_test.json
  bash scripts/evaluate_train.sh && bash scripts/evaluate_test.sh && bash scripts/evaluate.sh || return 1
  if grep -q '"lower_feature_r2": -9' scoring/scores_test.json; then echo "stale file survived"; return 1; fi
  cp scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$RES/"
  cp logs/eval_details_test.json "$RES/final_details_test.json"
  cp logs/eval_details_train.json "$RES/final_details_train.json"
}
if [ "$MODE" = full ]; then
  step final_scoring final_scoring
fi
ls -la "$RES"
echo "[audit] finished $(date -Is)"
