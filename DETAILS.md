# Overview

- **Paper ID:** 2510.22860
- **Title:** Far from the Shallow: Brain-Predictive Reasoning Embedding through Residual Disentanglement
- **Domain:** Computational neuroscience / language-model interpretability
- **TL;DR:** Separate lexical, syntactic, semantic and reasoning information in LLM hidden states, so that deeper reasoning signals can be studied without shallow linguistic confounds.

## Short Summary

The paper argues that full LLM hidden states are too entangled for clean brain-encoding analysis, because shallow linguistic features dominate linear prediction. It builds four feature-specific embeddings from a frozen LLM, validates that they are near-orthogonal and feature-specific, and uses them to model ECoG responses during natural speech comprehension.

## Key Results (paper)

- Qwen2.5-14B: features saturate at syntax layer 6, meaning layer 20 and reasoning layer 30. Qwen3-1.7B, the model used here, is reported at 9/16/19.
- Off-diagonal |cosine| among the embeddings is at most 0.045, against about 0.75 among raw hidden states.
- Lower-level probes drop on higher-level embeddings by 33.8%, 36.8% and 19.4%.
- The isolated reasoning embedding predicts ECoG variance that other features do not, peaking around 350–400 ms.

## This gym

Two experiments, both scored on held-out inputs by evaluators that rebuild every feature from the frozen Qwen3-1.7B:

- `residual_orthogonality`: redundancy with shallower layers and token-wise overlap on held-out natural speech.
- `residual_probe_specificity`: per-sentence minimal-pair probes on held-out paradigms and properties.

The ECoG analysis is not part of the gym.

---

# Problem Definition

## Research Question

Language-model hidden states mix several kinds of information: lexical identity, syntax, conceptual meaning and multi-step inference. The question is whether a frozen language model's hidden states can be turned into four feature spaces (lexicon, syntax, meaning, reasoning) that each carry their own kind of information while sharing as little as possible with the shallower ones.

## Why It Matters

Brain-encoding and behavioural analyses that use whole hidden states tend to be dominated by shallow lexical and syntactic signal. Features that isolate deeper, reasoning-related information, without lower-level confounds, let such analyses ask what the deeper information explains on its own.

## Setting

- The model is fixed: Qwen3-1.7B (28 transformer layers plus the embedding layer, hidden size 2048), run in float32.
- The lexicon feature is the embedding-layer state (layer 0).
- Each of syntax, meaning and reasoning is anchored at one transformer layer, ordered syntax < meaning < reasoning. Its feature is that layer's state with a linear function of the shallower anchors' states removed (see `briefing/evaluation.md` for the exact contract).
- Which layers to anchor at, and which linear maps to remove, are the open choices.

## Success Criteria

A good set of features does both of the following on inputs it never saw:

1. **Specificity.** A linear probe on a feature recognises the matching kind of linguistic contrast:
   - syntax: grammatical vs ungrammatical;
   - meaning: plausible vs implausible concept–property;
   - reasoning: a property inherited correctly through a novel word vs incorrectly.

   Probes for lower-level contrasts should do worse on the higher-level features.
2. **Separation.** On natural running speech, each feature is hard to predict linearly from the shallower layers, and the four features are nearly orthogonal token by token.

Improving one side by giving up the other does not count. Features that keep no information fail outright. Features that keep shallow information score badly on separation.

---

# Paper's Method

## Key Contribution

The paper introduces residual disentanglement for language-model hidden states. It first localises the layers where syntax, meaning and reasoning emerge. It then regresses lower-level layer information out of the higher-level layers with ridge regression, leaving feature-specific embeddings.

## Approach (Algorithm 1)

1. **Minimal-pair probing (Sec. 2.3).**
   - Every sentence of BLiMP (syntax), COMPS-BASE (meaning) and COMPS-WUGS-DIST (reasoning) is fed to the model in isolation, and the final-token hidden state of every layer is kept.
   - A logistic-regression classifier is trained per layer to tell acceptable from unacceptable sentences.
   - Each feature's saturation layer is the earliest layer after which no later layer improves accuracy by ε or more.
   - The layers come out in order, L_s < L_m < L_r.
2. **Residual embeddings (Sec. 2.4).**
   - E_l = H_0.
   - E_s = H_s − g_l(H_0), E_m = H_m − g_s(H_s), E_r = H_r − g_r(H_m).
   - Each g is a linear ridge regression with α chosen by 4-fold cross-validation. It is fit on every token of about 160k tokens from 16 *This American Life* episodes, with 50 tokens of context.
3. **Validation (Sec. 4).**
   - Sample-axis orthogonality.
   - Token-wise |cosine| among residuals of at most 0.045, against about 0.75 among hidden states.
   - Re-probing the residuals: each keeps its own task, and lower-level tasks drop on higher residuals by 33.8%, 36.8% and 19.4%.
4. **Brain encoding.** Ridge encoders from each embedding to Podcast-ECoG high-gamma responses.

## Reproduction in this workspace

`method/residual_disentanglement.py` implements steps 1–2 on Qwen3-1.7B in float32 and writes a `feature_map.npz` (layers and ridge maps).

**Probing**
- 1,000 pairs per task from the visible data.
- Per-sentence probes with grouped 4-fold CV.
- ε = 0.02. Each anchor is searched above the previous one.

**Ridge**
- Fit on a seed-dependent sample of 160k tokens of *This American Life* episodes. Episodes reserved for evaluation are excluded.
- 4-fold CV with α ∈ 10^-1..10^7.

**Selected layers:** 8/13/16 on 3 of 5 seeds; one seed picks 8/16/17, another 8/9/16. The paper's table gives 9/16/19 for this model.

Step 3 is done by the gym's evaluators on held-out inputs. Step 4, the ECoG encoding analysis, is not reproduced.

---

# Evaluation

## What a method submits

Each run of a method writes one file, `checkpoints/<method_name>/<run>/feature_map.npz` (any depth below `checkpoints/<method_name>/`). It holds:

| key | shape / dtype | meaning |
|---|---|---|
| `layers` | int, shape (3,) | anchor layers (syntax, meaning, reasoning); strictly increasing, each in [1, 28] |
| `W_<f>_from_<g>` | float, (2048, 2048) | optional; linear map from shallower group `g` to feature `f` |
| `b_<f>` | float, (2048,) | optional bias of feature `f` |

Here `f` is one of `syntax`, `meaning` or `reasoning`, and `g` is a shallower group: `lexicon` < `syntax` < `meaning` < `reasoning`.

The evaluator rebuilds every feature itself from the frozen model:

```
E_lexicon = H_0
E_f       = H_{L_f} - sum_g H_{L_g} @ W_<f>_from_<g> - b_<f>
```

`H_l` is the layer-`l` hidden state, with `L_lexicon = 0`. A missing `W` or `b` counts as zero. Any other key, a wrong shape, a non-finite value, or layers that are out of range or not strictly increasing fails the run.

The evaluator never reads numbers, flags or files a method writes about itself; `run_info.json` and the like are ignored. Each subdirectory of `checkpoints/` is one method, and its score is the mean over its runs. A run that fails gets the worst value of every metric, and that worst value enters the mean.

## Metrics

The evaluator computes every metric on inputs held out from the visible data:

- different BLiMP paradigms;
- different COMPS properties with unseen nonce words;
- different natural-speech transcripts.

### `residual_probe_specificity`

For each task (syntax, meaning, reasoning) the evaluator extracts the final-token feature of every sentence of every minimal pair. It trains a per-sentence logistic regression (acceptable vs unacceptable; L2, C = 1, intercept; features standardised on the training fold). Accuracy comes from grouped 5-fold cross-validation: the two sentences of a pair, and every pair sharing a COMPS property, stay in one fold.

| metric | direction | definition |
|---|---|---|
| `specificity_gap` (primary) | higher | Mean over (syntax task, meaning feature), (syntax task, reasoning feature) and (meaning task, reasoning feature) of: own-feature accuracy − (0.5 + \|higher-feature accuracy − 0.5\|). |
| `matching_probe_accuracy` | higher | Mean of syntax/syntax, meaning/meaning and reasoning/reasoning accuracy. |
| `reasoning_probe_accuracy` | higher | Reasoning task on the reasoning feature. |
| `lower_task_leakage` | lower | Mean \|accuracy − 0.5\| over the three cells above. |

**Gate:** if any task scores below 0.53 on its own feature, the run fails. That is chance plus three binomial standard errors.

### `residual_orthogonality`

These metrics are computed on held-out natural speech: every token, with 50 tokens of left context.

| metric | direction | definition |
|---|---|---|
| `lower_feature_r2` (primary) | lower | Mean over syntax, meaning and reasoning of a cross-validated ridge R² (2 folds by document halves, best of α ∈ 10^0..10^6). Each feature is predicted from the standardised raw states at the anchor layers of all shallower groups. |
| `reasoning_lower_r2` | lower | The same R² for the reasoning feature alone. |
| `offdiag_mean_abs_cosine` | lower | Mean over the 6 feature pairs of the token-wise \|cosine\| between mean-centred features. |
| `offdiag_max_abs_cosine` | lower | The largest of those 6 values. |

### Ranking

Methods are compared with the reference method. Each metric's improvement over the reference, in its better direction, is divided by the reference's spread across seeds. The results are then weighted by the coefficients and experiment weights in `scoring/reference.json`.

## How to run

- `bash scripts/evaluate.sh` scores every method under `checkpoints/` on the visible slice. It writes `scoring/scores.json`.
- `bash scripts/evaluate_train.sh` does the same and writes `scoring/scores_train.json`.

Both slices use the same code path and the same metrics:

- **Visible slice:** visible BLiMP paradigms, visible COMPS properties, and three reserved development episodes.
- **Hidden slice:** run by the gym with `scripts/evaluate_test.sh` (no arguments); the method never sees its inputs.

The evaluator needs the model from `scripts/download.sh`. It uses a GPU when available and caches the hidden states of its inputs.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 52m | **GPU**: 2.4h
- **Jobs**: 14 total (12 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-09] - core_claim_plus (hardening iteration)
- Paper's procedure restored and checked on 5 seeds of Qwen3-1.7B: per-sentence minimal-pair probes, ordered saturation layers (8/13/16 on 3 seeds), and ridge maps fit on 160k tokens of *This American Life* with 4-fold CV.
- Orthogonality claim reproduced on held-out natural speech:
  - lower-layer R² 0.012 against 0.568 for raw hidden states;
  - mean / max |cosine| 0.030 / 0.049 against 0.336 / 0.792 (paper: ≤ 0.045).
- Probe-specificity claim reproduced in direction only. The gap is 0.019 against 0.009 for raw states, positive on every paired seed, but far smaller than the paper's 20–37% drops.
- ECoG encoding is not reproduced, so the milestone stays at `core_claim_plus`.
- Evaluation hardened; see `HARDENING.md`.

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
