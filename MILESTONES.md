# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 22:07] - core_claim_plus
- Final verification confirmed the workspace remains at `core_claim_plus`.
- Rechecked method/problem separation, download URLs, evaluator artifact handling, train/test scoring slices, and `python validate.py --compare`.
- Regenerated `scoring/scores.json` from the packaged two-seed artifacts; no additional reproduction jobs were needed.

### [2026-06-23 22:04] - core_claim_plus
- Audited the completed reproduction with two subagents and a local validation pass.
- Fixed `scripts/baseline.sh` so it forwards the requested artifact to `scripts/evaluate.sh`.
- Pinned Python dependencies to the versions already used by the successful container setup and re-ran compile, baseline evaluation, aggregate evaluation, and `python validate.py --compare`.

### [2026-06-23 21:59] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Tightened method-agnostic documentation and evaluator interface comments for future scientist agents.
- Verified download URLs and re-ran `python validate.py --compare`; all checks pass.

### [2026-06-23 21:54] - core_claim_plus
- Restored `scripts/run.sh` to run the two-seed Qwen3-1.7B residual-disentanglement reproduction and all evaluation slices.
- Expanded `scoring/scores.json` to include the declared hierarchy, orthogonality-gain, and probe-specificity metrics computed from the existing artifacts.
- Re-ran compile, evaluation, train/test evaluation, and `python validate.py --compare`; all checks pass.

### [2026-06-23 21:34] - core_claim_plus
- Continuation audit after milestone reset confirmed the implementation still qualifies as the paper's actual residual-disentanglement algorithm rather than a surrogate.
- Re-ran the packaging and scoring checks: `python validate.py --compare` and standalone multi-artifact evaluation pass.
- Restored the milestone to `core_claim_plus`; higher milestones would require adding the full ECoG encoding analysis or additional appendix-scale model/probe experiments.

### [2026-06-23 21:32] - core_claim_plus
- Reproduced the paper's residual-disentanglement algorithm on the scaled Qwen3-1.7B setting across two seeds.
- Latest aggregate scores show ordered feature emergence (`hierarchy_correct=1.0`), reduced residual overlap (`offdiag_mean_abs_cosine=0.043` versus raw `0.333`), and positive residual probe specificity (`specificity_gap=0.203`).
- `python validate.py --compare` passes, and `eval/` remains separated from `method/`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
