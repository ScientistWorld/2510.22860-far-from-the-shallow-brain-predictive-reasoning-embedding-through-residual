# Overview

- **Paper ID:** 2510.22860
- **Title:** Far from the Shallow: Brain-Predictive Reasoning Embedding through Residual Disentanglement
- **Domain:** Computational neuroscience / language-model interpretability
- **TL;DR:** The paper separates lexical, syntactic, semantic, and reasoning information in LLM hidden states so deeper reasoning signals can be studied without shallow linguistic confounds.

## Short Summary

The paper argues that full LLM hidden states are too entangled for clean brain-encoding analysis because shallow linguistic features dominate linear prediction. It identifies feature-specific layers using minimal-pair probes, then constructs residual embeddings by regressing lower-level layers out of higher-level layers. The resulting embeddings are validated by orthogonality and probing, then used to model ECoG responses during natural speech comprehension.

## Key Results

- Qwen2.5-14B shows ordered feature saturation at syntax layer 6, meaning layer 20, and reasoning layer 30.
- Qwen3-1.7B, the scaled model used here, is reported with syntax layer 9, meaning layer 16, and reasoning layer 19.
- Residual embeddings reduce off-diagonal cosine overlap to at most 0.045, while raw hidden states can show much larger overlap.

---

# Problem Definition

## Research Question

Language-model hidden states mix several linguistic and cognitive signals. The problem is to separate representations associated with shallow linguistic processing from representations associated with deeper inference, then test whether those separated signals behave like distinct components rather than one entangled feature space.

## Why It Matters

Brain and behavior analyses that use full language-model hidden states can over-credit easy lexical or syntactic information. A useful benchmark should reward systems that expose deeper reasoning-related information while controlling for lower-level confounds.

## Success Criteria

A successful solution should identify an ordered progression from lexical and syntactic information to meaning and reasoning, produce feature representations that are minimally redundant with one another, and preserve enough task-relevant information that each feature remains most useful for its intended probing task.

---

# Paper's Method

## Key Contribution

The paper introduces residual disentanglement for language-model hidden states. It localizes layers where syntax, meaning, and reasoning emerge, then removes lower-level layer information from higher-level layers with ridge regression to isolate feature-specific embeddings.

## Approach

The method first runs minimal-pair probes on hidden states from every model layer. A logistic regression classifier scores whether each layer distinguishes correct from incorrect sentence pairs for syntax, meaning, and reasoning tasks. The earliest layer whose probe performance saturates is selected for each feature.

After layer selection, four embeddings are constructed. The lexical embedding is layer 0. The syntax embedding is the residual of the syntax layer after predicting it from the lexical layer. The meaning embedding is the residual of the meaning layer after predicting it from the syntax layer. The reasoning embedding is the residual of the reasoning layer after predicting it from the meaning layer. Each prediction map is a ridge regression fit on a larger text corpus.

The paper then validates that the residual embeddings are nearly orthogonal and feature-specific, and uses them as inputs to ridge encoding models for ECoG responses.

## Main Claims

The primary claim is that residual disentanglement exposes a reasoning-specific representation that is not reducible to lexical, syntactic, or semantic information. The key validation claims are that linguistic features emerge in a depth-ordered hierarchy, residual embeddings are nearly orthogonal, and each residual retains information most relevant to its target feature. The neuroscience claim is that the isolated reasoning signal has distinct spatiotemporal brain-alignment behavior, including a later temporal peak.

## Reproduction Scope

This workspace implements the computational residual-disentanglement pipeline and validates the hierarchy and disentanglement claims with a scaled Qwen-family model. The full ECoG encoding analysis is documented as remaining work because the original setup used Qwen2.5-14B, a 160k-token transcript corpus, and multi-hour CPU encoding over public ECoG recordings.

---

# Evaluation

## Metrics

The benchmark scores candidate artifacts on three properties:

- `hierarchy_correct`: whether selected feature layers follow the expected order, with lexical before syntax, syntax before meaning, and meaning before reasoning. Higher is better.
- `offdiag_mean_abs_cosine` and `offdiag_max_abs_cosine`: average and worst-case absolute cosine overlap among the four submitted feature representations. Lower is better because overlap indicates entanglement.
- `specificity_gap`: diagnostic probes should work best on the matching feature and worse on non-matching features. Higher is better.

Constraint metrics are scored alongside benefit metrics. A candidate that improves the layer-ordering or task-specificity scores by collapsing all features into the same representation should be penalized by the overlap metrics.

## Artifact Contract

A candidate method must write one or more JSON artifacts containing:

- the selected layer index for each feature group;
- pairwise feature-overlap summaries or the matrices needed to compute them;
- probe scores for matching and non-matching feature/task pairs.

`scripts/evaluate.sh` reads these artifacts and writes `scoring/scores.json`. It does not run candidate training or inference code. Any future method that writes the same artifact fields can be scored without changing the evaluator.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 23m | **GPU**: 0.1h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-23 18:41] - core_claim_plus
- Completed a second grouped-CV setting with a larger residual corpus while keeping the paper's residual-disentanglement algorithm unchanged.
- The layer hierarchy remained stable at syntax 5, meaning 13, reasoning 15.
- Residual orthogonality improved: mean off-diagonal cosine dropped from 0.074 to 0.062, and max off-diagonal cosine dropped from 0.335 to 0.265.
- Residual probe specificity improved from 0.193 to 0.207.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 18:47] - core_claim
- Prepared a follow-up two-seed run to test stability beyond the minimum setting.
- Added multi-artifact evaluation support while preserving the original reference-matched method names for the first run.

### [2026-06-23 21:28] - core_claim_plus
- Completed a second grouped-CV seed with the same Qwen3-1.7B scale and residual-corpus size.
- Both seeds reproduced the ordered syntax-meaning-reasoning layer hierarchy.
- The seed-21 run matched the paper's residual orthogonality bound closely: residual max cosine 0.044 versus reference 0.045.
- Aggregated two-seed scores validate against `reference.json`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 21:34] - core_claim_plus
- Continuation audit after milestone reset confirmed the implementation still qualifies as the paper's actual residual-disentanglement algorithm rather than a surrogate.
- Re-ran the packaging and scoring checks: `python validate.py --compare` and standalone multi-artifact evaluation pass.
- Restored the milestone to `core_claim_plus`; higher milestones would require adding the full ECoG encoding analysis or additional appendix-scale model/probe experiments.

### [2026-06-23 21:32] - core_claim_plus
- Reproduced the paper's residual-disentanglement algorithm on the scaled Qwen3-1.7B setting across two seeds.
- Latest aggregate scores show ordered feature emergence (`hierarchy_correct=1.0`), reduced residual overlap (`offdiag_mean_abs_cosine=0.043` versus raw `0.333`), and positive residual probe specificity (`specificity_gap=0.203`).
- `python validate.py --compare` passes, and `eval/` remains separated from `method/`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 21:34] - core_claim_plus
- Continuation audit after milestone reset confirmed the implementation still qualifies as the paper's actual residual-disentanglement algorithm rather than a surrogate.
- Re-ran the packaging and scoring checks: `python validate.py --compare` and standalone multi-artifact evaluation pass.
- Restored the milestone to `core_claim_plus`; higher milestones would require adding the full ECoG encoding analysis or additional appendix-scale model/probe experiments.

### [2026-06-23 21:32] - core_claim_plus
- Reproduced the paper's residual-disentanglement algorithm on the scaled Qwen3-1.7B setting across two seeds.
- Latest aggregate scores show ordered feature emergence (`hierarchy_correct=1.0`), reduced residual overlap (`offdiag_mean_abs_cosine=0.043` versus raw `0.333`), and positive residual probe specificity (`specificity_gap=0.203`).
- `python validate.py --compare` passes, and `eval/` remains separated from `method/`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 21:34] - core_claim_plus
- Continuation audit after milestone reset confirmed the implementation still qualifies as the paper's actual residual-disentanglement algorithm rather than a surrogate.
- Re-ran the packaging and scoring checks: `python validate.py --compare` and standalone multi-artifact evaluation pass.
- Restored the milestone to `core_claim_plus`; higher milestones would require adding the full ECoG encoding analysis or additional appendix-scale model/probe experiments.

### [2026-06-23 21:32] - core_claim_plus
- Reproduced the paper's residual-disentanglement algorithm on the scaled Qwen3-1.7B setting across two seeds.
- Latest aggregate scores show ordered feature emergence (`hierarchy_correct=1.0`), reduced residual overlap (`offdiag_mean_abs_cosine=0.043` versus raw `0.333`), and positive residual probe specificity (`specificity_gap=0.203`).
- `python validate.py --compare` passes, and `eval/` remains separated from `method/`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 21:34] - core_claim_plus
- Continuation audit after milestone reset confirmed the implementation still qualifies as the paper's actual residual-disentanglement algorithm rather than a surrogate.
- Re-ran the packaging and scoring checks: `python validate.py --compare` and standalone multi-artifact evaluation pass.
- Restored the milestone to `core_claim_plus`; higher milestones would require adding the full ECoG encoding analysis or additional appendix-scale model/probe experiments.

### [2026-06-23 21:32] - core_claim_plus
- Reproduced the paper's residual-disentanglement algorithm on the scaled Qwen3-1.7B setting across two seeds.
- Latest aggregate scores show ordered feature emergence (`hierarchy_correct=1.0`), reduced residual overlap (`offdiag_mean_abs_cosine=0.043` versus raw `0.333`), and positive residual probe specificity (`specificity_gap=0.203`).
- `python validate.py --compare` passes, and `eval/` remains separated from `method/`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 21:34] - core_claim_plus
- Continuation audit after milestone reset confirmed the implementation still qualifies as the paper's actual residual-disentanglement algorithm rather than a surrogate.
- Re-ran the packaging and scoring checks: `python validate.py --compare` and standalone multi-artifact evaluation pass.
- Restored the milestone to `core_claim_plus`; higher milestones would require adding the full ECoG encoding analysis or additional appendix-scale model/probe experiments.

### [2026-06-23 21:32] - core_claim_plus
- Reproduced the paper's residual-disentanglement algorithm on the scaled Qwen3-1.7B setting across two seeds.
- Latest aggregate scores show ordered feature emergence (`hierarchy_correct=1.0`), reduced residual overlap (`offdiag_mean_abs_cosine=0.043` versus raw `0.333`), and positive residual probe specificity (`specificity_gap=0.203`).
- `python validate.py --compare` passes, and `eval/` remains separated from `method/`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.9h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
