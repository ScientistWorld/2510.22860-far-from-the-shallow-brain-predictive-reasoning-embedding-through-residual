# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 15:10] - none
- Read the paper and identified the core method: layer-wise minimal-pair probing followed by ridge residualization of lower-level hidden states out of higher-level hidden states.
- Implemented a scaled Qwen-family reproduction pipeline and prepared the first compute job, but no method artifact from a real model run has completed yet.

### [2026-06-23 15:22] - none
- Audited the existing implementation and confirmed it contains the paper's actual computational steps rather than a surrogate model.
- Fixed the saturation-layer selector so syntax, meaning, and reasoning layers are selected independently; the layer-hierarchy metric can now fail honestly instead of being forced by construction.
- Re-ran lightweight validation: Python compilation and `python validate.py --reference-only` pass.

### [2026-06-23 15:34] - method_runs
- Completed a one-GPU Qwen3-1.7B run of the paper's hidden-state probing, saturation-layer selection, ridge residualization, and residual-probe evaluation pipeline.
- Produced `checkpoints/residual_disentanglement/residual_results.json` and `scoring/scores.json` from a real model artifact.
- The run supports `method_runs` but not `core_claim`: residual orthogonality is strong, but the meaning layer saturated too early in the reduced local diagnostic.

### [2026-06-23 15:41] - method_runs
- Completed a larger one-GPU run with real COMPS base and COMPS-WUGS-DIST stimuli.
- The method still runs end to end, but the core hierarchy and specificity claims remain unsupported because COMPS properties/concepts leak across random folds.
- Added property-grouped probe cross-validation so the next run must generalize to held-out COMPS properties instead of memorizing repeated lexical cues.

### [2026-06-23 18:35] - core_claim
- Completed the grouped-CV Qwen3-1.7B reproduction with real COMPS stimuli.
- The scaled layer hierarchy now matches the paper's ordering: syntax 5, meaning 13, reasoning 15, with `hierarchy_correct=1`.
- Residualization reduces mean off-diagonal cosine from 0.398 to 0.074 and residual probes show a positive matching-feature specificity gap of 0.193.
- This supports the central claim at reduced scale, though residual max cosine remains higher than the paper's reported value.

### [2026-06-23 18:41] - core_claim
- Completed a second grouped-CV setting with a larger residual corpus while keeping the paper's residual-disentanglement algorithm unchanged.
- The layer hierarchy remained stable at syntax 5, meaning 13, reasoning 15.
- Residual orthogonality improved: mean off-diagonal cosine dropped from 0.074 to 0.062, and max off-diagonal cosine dropped from 0.335 to 0.265.
- Residual probe specificity improved from 0.193 to 0.207.
- The max off-diagonal cosine remains too high for a stronger milestone; the reproduced core claim is based on stable hierarchy, reduced mean overlap, and positive residual specificity.

## Stop Justification
- Stopping at `core_claim`: the reusable environment reproduces the central result on a scaled Qwen-family model. Further progress toward `core_claim_plus` would require reducing the worst-case residual cosine substantially, likely via larger model/data runs or the full neural encoding scale, which is outside the current reproduction's practical budget.
