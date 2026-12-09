# Train/Test Evaluation Design Notes

> Superseded by the hardening iteration (2026-12-09): the evaluators, artifact contract and experiments described here were replaced. See `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`.

## Checks performed

- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side.
- Confirmed both slices are method-agnostic artifact scorers and do not import from `method/`.
- Confirmed `scripts/evaluate_test.sh` calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed `scripts/evaluate_train.sh` calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Confirmed neither train nor test script hardcodes a method name; both enumerate artifact files or accept explicit artifact paths.
- Grepped for train/test cross-import leakage and found none.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test shell scripts.

## Changes made

- Fixed a scoring-design weakness in `scoring/reference.json`: absolute layer-index metrics had negative coefficients, which rewarded earlier layers even though the scientific target is ordered feature emergence. They are now diagnostic-only with coefficient `0.0`.
- Added required `description` fields to all reference metrics.
- Reweighted the experiments toward anti-shortcut constraints: hierarchy `0.45`, residual orthogonality `0.40`, probe specificity `0.15`.
- Added `min_hierarchy_gap` to both train and test evaluators to catch methods that satisfy one large layer gap while collapsing another boundary.
- Added `orthogonality_gain` and `residual_to_raw_cosine_ratio` to both slices so low residual overlap is judged relative to raw hidden-state overlap on the same held-out pair subset.
- Added `matching_probe_accuracy`, `cross_probe_accuracy`, and `worst_case_specificity_gap` to both slices to triangulate the specificity claim beyond a single mean gap.
- Added top-level `_slice` markers to generated train/test score payloads.

## Split design

- The train slice scores lower/visible hierarchy and residual interactions: lexicon-syntax, lexicon-meaning, syntax-meaning, plus one set of off-diagonal probe pairs.
- The test slice scores held-out upper/reasoning-facing interactions: lexicon-reasoning, syntax-reasoning, meaning-reasoning, plus different off-diagonal probe pairs.
- Both slices read the same method artifact interface and compute the same metric names, but the held-out slice uses different feature-pair subsets. This should expose methods that overfit the visible lower/mid-level train checks while preserving a similar level of difficulty for legitimate methods.

## Runtime concerns for the next iteration

- The evaluators intentionally do not rerun expensive model inference; they trust `residual_results.json` artifacts. The next runner should verify that future method artifacts contain `layers`, `raw_cosine`, `residual_cosine`, and `feature_probe` with the expected keys.
- The train/test split is metric-subset based rather than sample-file based because the available artifact already aggregates expensive inference outputs. If a later method begins saving per-sample residuals or probe predictions, the test split could be strengthened further with a true held-out data partition.
- `worst_case_specificity_gap` may be negative for weak methods; that is expected and useful, but the next runner should verify it does not saturate for the current reproduction.
