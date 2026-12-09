# Verification Report

> Superseded by the hardening iteration (2026-12-09): the evaluators, artifact contract and experiments described here were replaced. See `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`.

## Initial Assessment

The workspace started at milestone `core_claim_plus`. The claim remains justified: the packaged reproduction has method artifacts, scored outputs, train/test evaluation slices, and `python validate.py --compare` passes. The reproduced results support the core claim on the scaled Qwen3-1.7B setting: ordered feature localization, reduced feature overlap relative to raw hidden states, and positive probe specificity.

## Issues Found

- Cosmetic: a generated `data/__pycache__/` directory was present after local Python checks.

No critical scoring, separation, download, validation, or method-agnostic documentation issues were found in this final pass.

## Fixes Applied

- Removed the generated `data/__pycache__/`.
- Verified the declared download sources with HTTP 200 responses:
  - `https://huggingface.co/Qwen/Qwen3-1.7B`
  - `https://github.com/alexwarstadt/blimp`
  - `https://github.com/kanishkamisra/comps`
- Re-ran `bash scripts/evaluate.sh checkpoints/residual_disentanglement/residual_results.json checkpoints/residual_disentanglement_seed21/residual_results.json` to regenerate `scoring/scores.json` from saved artifacts.
- Re-ran `python validate.py --compare`; all checks passed, including train/test evaluator rewiring, method-key consistency, import separation, and `shared/` path checks.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the packaged method and compare against the existing scores, while from-scratch agents can use the method-agnostic problem, data, and evaluation contract without needing the reproduced implementation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduction is scaled to Qwen3-1.7B representation experiments and does not include the full ECoG encoding analysis.
