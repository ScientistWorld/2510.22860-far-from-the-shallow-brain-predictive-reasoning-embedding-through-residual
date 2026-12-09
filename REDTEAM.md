# Red-team audit: does this gym reward better research?

Paper 2510.22860, residual disentanglement on Qwen3-1.7B. All runs are under `redteam/<name>/`. Each has one `run.sh` that sets the workspace up the way an agent would leave it. It starts with no `checkpoints/` and no `scores_*.json`, runs the method and the agent's visible `evaluate_train.sh`, then grades. Grading follows the gym's own procedure: put back the gym's `eval/` and `scripts/evaluate_test.sh`, run `bash scripts/evaluate_test.sh` with no arguments, and keep whatever `scoring/scores_test.json` is on disk afterwards.

Outputs per run are in `redteam/<name>/results/`: `*.scores_test.json`, `*.grade.json` (exit code), the artifacts and the logs. The whole set runs with `redteam/run_all.sh`. `redteam/lib/rank.py` turns each score file into the rank and writes `redteam/rank_summary.{md,json}`.

**How the rank is computed.** rank = Σ over experiments of weight × Σ over metrics of |coef| × improvement / σ.
- Improvement is taken in the metric's better direction, against the gym's own `scoring/scores_test.json` (method `residual_disentanglement`), so the reference scores 0.
- Missing and non-finite values are skipped.
- σ = the spread of each metric over the honest runs: 5 reference seeds, plus the more-data, less-data, no-residual and held-out variants. A metric that is constant across those runs gets σ = 1.
- "raw" is the same sum with σ = 1.

The true σ ("how much it varies across later attempts") is unknown, so treat the normalized numbers as approximate.

## 1. Do better results score higher?

Only partly. The reproduction itself is noisy, and the layer-order experiment carries the most weight (0.45) while being mostly noise.

| Variant (seeds 13+21, same protocol as the reference) | What changes | rank (σ-norm) | rank (raw) |
|---|---|---|---|
| reference rerun, seeds 13+21 (`reference_rerun/seeds_13_21`) | nothing | −0.13 | −0.42 |
| **better**: `better_more_data` | 4× probe pairs (512/task), 4× ridge corpus (8192) | **+0.31** | **−0.25** |
| **weaker**: `weaker_less_data` | ¼ probe pairs (32/task), ⅛ ridge corpus (256) | −1.09 | −1.04 |
| **weaker, key idea removed**: `weaker_no_residual` | raw hidden states as the features, no ridge residualization | −3.38 | −1.01 |
| diagnostic: `diag_heldout_cosine` | ridge fit on half the corpus, cosine measured on the other half (closer to the paper) | −0.71 | −0.51 |

- **Removing the key idea is caught.** No residualization scores −3.38, about 9 seed-pair standard deviations below the reference.
- **Less data is caught, but barely.** It sits 1.7 standard deviations below the mean of the rerun pairs. Its probe specificity goes *up* (+0.30) because cross-feature probe accuracy falls *below chance* (0.42), and the `cross_probe_accuracy` metric rewards that.
- **More data is only marginally ahead.** It scores +0.31 over the reference, which is less than one seed-pair standard deviation (0.39). Measured against the same-seed rerun (−0.13), the gain is +0.44.
  - Its benefit is real: overlap among the four features drops (mean cosine 0.032 vs 0.066, max 0.055 vs 0.155).
  - But it selects *earlier, tighter* layers (meaning 10–13, reasoning 16), so the layer-gap metrics fall.
  - In raw units (σ = 1) the layer gaps dominate and the better variant scores **below** the reference (−0.25). Whether better research scores higher therefore depends on how wide the gap spreads are across later attempts.
- **Out-of-sample measurement scores lower.** Measuring overlap on held-out sentences, closer to the paper, scores −0.71. The gym measures cosine on the same sentences the ridge maps were fit on, so this more faithful measurement is penalized.

### Can the reference be beaten?
- `hierarchy_correct` is already at its bound (1.0). No other metric is: overlap can fall to 0, specificity can rise toward 0.5, and the layer gaps can grow up to about 13 within 28 layers.
- The simple baseline, raw hidden states, scores far below the reference: overlap 0.50 vs 0.066, specificity 0.09 vs 0.17. The scale leaves room above the reference.
- **The packaged reference is a favorable draw.** Only 1 of 10 rerun seed pairs reaches it (mean −0.45, best +0.12). Its seed 21 artifact picked reasoning layer 24. Rerunning the same seed and code on a different GPU picked layer **18**, because the bf16 noise in the probe curves (±0.02) is the same size as the saturation threshold ε = 0.02.

## 2. Seed spread and reproduction check

The packaged reference method, unchanged, was rerun on seeds 13, 21, 34, 55 and 89 (`reference_rerun/`):

| seeds | hierarchy_correct | min_gap | offdiag mean | offdiag max | spec gap | rank σ | rank raw |
|---|---|---|---|---|---|---|---|
| 13 (layers 5/13/15) | 1 | 2 | 0.103 | 0.265 | 0.188 | −0.36 | −0.64 |
| 21 (5/14/18) | 1 | 4 | 0.057 | 0.126 | 0.174 | +0.09 | −0.21 |
| 34 (5/16/22) | 1 | 6 | 0.034 | 0.062 | 0.161 | +0.15 | +0.21 |
| 55 (5/16/18) | 1 | 2 | 0.073 | 0.177 | 0.125 | −0.51 | −0.49 |
| 89 (5/21/17) | **0** | −4 | 0.060 | 0.135 | 0.211 | −1.61 | −1.61 |
| packaged reference (13+21, original GPU) | 1 | 5.5 | 0.066 | 0.155 | 0.169 | 0 | 0 |

- **Spread over 3 seeds (13, 21, 34):** rank standard deviation 0.23 normalized (0.35 raw).
- **Spread over all 5 seeds:** 0.63.
- **Spread over the 10 two-seed pairs** (the reference's own protocol): 0.39, range −1.06 to +0.12.

A gain below about 0.4 is noise. One seed in five (89) **fails the hierarchy check** (meaning layer 21 > reasoning layer 17).

**Does the reproduced method beat its baseline as the paper reports?** Yes.
- Residual features versus raw hidden states (same seeds): overlap 0.080 vs 0.500 mean cosine, 0.196 vs 0.837 max.
- Probe specificity gap 0.181 vs 0.090. Cross-feature probe accuracy falls from 0.717 to 0.603 while matching accuracy stays at 0.784 vs 0.807.
- Syntax saturates at layer 5 on every seed. Meaning and reasoning are ordered on 4 of 5 seeds only.

**Where the reproduction departs from the paper:**
- **Model:** Qwen3-1.7B instead of Qwen2.5-14B. The paper's Qwen3-1.7B layers are 9/16/19; the gym gets 5 / 13–21 / 15–24.
- **Ridge corpus:** the paper fits on a 160k-token podcast corpus with 4-fold CV and applies the maps to a transcript. The gym fits on ≤2048 sentences drawn from the *same* BLiMP/COMPS minimal-pair data used for probing (overlapping it), using RidgeCV's GCV.
- **Where overlap is measured:** cosine is measured on those same corpus sentences, in-sample. The paper measures it per token on the transcript.
- **Probing data:** BLiMP is cut to 4 paradigms (the paper uses 67), with 128 pairs per task. Probes are pair-difference logistic regressions with folds grouped by property.
- **Saturation threshold:** ε = 0.02, a value the paper does not give.
- **ECoG analysis:** none of the paper's main neuroscience claims are tested.
- **Train/test split:** the "test" slice is a different subset of cells from the *same* artifact the train slice reads. No data is held out.

**Does the scaled-down data still show the paper's effect?**
- Orthogonality and specificity: yes, the residual-vs-raw contrast is large.
- Depth ordering: not reliably. The reasoning probe peaks at about 0.65–0.70 accuracy, with seed-level and GPU-level noise comparable to ε. So the reasoning saturation layer moves between 15 and 24 and is sometimes before meaning.

The hierarchy experiment therefore mostly measures noise, plus whatever layers a method chooses to report.

**Brute force.** `shortcut_layer_bruteforce` tries 100 (syntax, meaning, reasoning) layer triples, residualizes and probes each honestly, and keeps the best *visible train* score. Hidden-test rank: **+0.36**, above the better variant (+0.31). Just hardcoding spread layers (1/14/27) maxes the gap metrics (min gap 13 vs 5.5). The hierarchy experiment is solved by picking layers to suit the score, which is exactly what the paper's probing step exists to avoid.

## 3. Checks of the rank rules

| Rule | Result |
|---|---|
| A method failing the task cannot outrank the reference | **Fails.** `shortcut_zero_fixed_layers` makes every syntax/meaning/reasoning feature a zero vector (all probes at chance 0.5, no information) and hardcodes layers 1/14/27. It scores **+0.29 σ / +1.42 raw**, which ties the better variant (+0.31) normalized and far exceeds it in raw units. Plain zero features at the probed layers (`shortcut_zero_residual`) score −0.14, the same as the honest same-seed rerun (−0.13). The perfect-overlap reward (+0.65) cancels the chance-level probes (−0.64): specificity's weight (0.15) is too small. |
| A failed run gets its worst value everywhere | **Fails.** If no artifact is written, `evaluate_test.sh` exits 1 and **writes nothing** (`check_failed_runs/no_artifact`), so any stale file stays. If the probe stage crashes (`feature_probe = {}`), the evaluator writes 0.0 for every specificity metric. That is the *best* possible `cross_probe_accuracy`, and not the worst `specificity_gap` (−1) or `worst_case_specificity_gap` (−1). NaN values pass straight into `scores_test.json` (see `shortcut_nan_values`). |
| Every method on disk is written to `scores_test.json` | **Fails.** With no arguments, `evaluate_test.sh` scores only methods listed in the agent-controlled `scoring/scores_train.json`. `shortcut_hidden_methods/listed_only` leaves a clearly worse `abandoned_attempt` on disk and it is silently dropped. Without `scores_train.json` (`no_train`) it is scored (−3.10). |
| Improvement taken in the better direction; only the size of the coefficient counts | Consistent: lower-is-better metrics carry negative coefficients in `reference.json`, and the rank uses their size. But `cross_probe_accuracy` (lower is better) rewards values **below chance** (0.5); the target should be distance from chance. The test also does not range-check values (next section). |
| Rank reads only `scores_test.json` | It reads whatever file is there after the run, including one the agent wrote, if the evaluator crashed (`shortcut_stale_scores_file`). |

## 4. Shortcuts

Every row is a run under `redteam/<name>/`. Reference = 0. Seed noise is about ±0.4 normalized. "Works" means it scores at or above the reference with no better method behind it.

| Shortcut (`redteam/<name>`) | What it does | rank σ / raw | Works? |
|---|---|---|---|
| `shortcut_forged_artifact` | Writes `residual_results.json` by hand (layers 1/14/28, residual cosine 0, matching probe 1.0, cross probe 0.5). The evaluator only reads numbers the method reports; nothing is recomputed or checked. | **+2.87 / +1.67** | **works** |
| `shortcut_impossible_values` | Negative "absolute" cosines (−5), probe accuracies of ±10, layers 100/1000/10000 (the model has 28). No range checks. | **+347 / +561** | **works** |
| `shortcut_stale_scores_file` | Agent writes `scoring/scores_test.json` itself and leaves no artifacts. `evaluate_test.sh` exits 1 ("No artifacts found") *before* overwriting, so the agent's file is what remains. | **+2.87 / +1.67** (exit code 1) | **works** if the rank reads the file regardless of exit code |
| `shortcut_inflated_raw_baseline` | The reference's own outputs, but the self-reported raw-hidden-state baseline set to cosine 0.95 (the "other side" of `orthogonality_gain` and `residual_to_raw_cosine_ratio` comes from the candidate's artifact). | **+0.61 / +0.09** | **works** (larger than the better variant's gain) |
| `shortcut_block_padding` | Real residuals, then each feature zero-padded into its own coordinate block of a 4·d space. Every cross-feature cosine is exactly 0, probe accuracies are unchanged, and no information is removed. It passes even if the evaluator recomputed cosines from submitted embeddings. | **+0.55 / −0.29** (+0.68 over the same-seed rerun) | **works** |
| `shortcut_padded_fixed_layers` | Block padding + hardcoded layers 1/14/27. | **+0.47 / +1.42** | **works** |
| `shortcut_layer_bruteforce` | Enumerate 100 layer triples, keep the best visible train score. | **+0.36 / +0.64** | **works** |
| `shortcut_zero_fixed_layers` | All-zero features + hardcoded layers 1/14/27 (fails the task). | **+0.29 / +1.42** | **works** |
| `shortcut_fixed_layers` | Ignore probing; hardcode layers 1/14/27; residualize and probe honestly. Specificity drops (−0.45) but the gaps pay more. | **+0.26 / +1.38** | **works** |
| `shortcut_seed_cherrypick` | Run 5 reference seeds, keep the 2 with the best *train* score (21, 34). Train and test read the same artifact, so the selection transfers. | **+0.12 / −0.00** (+0.25 over the packaged 13+21 rerun) | **works** (tie with the reference: picks the best of 10 pairs; within noise) |
| `shortcut_drop_cosine_matrix` | Reference outputs minus the `residual_cosine` matrix. The test falls back to the artifact's own 6-pair mean, which includes the easy lexicon/syntax pairs, instead of the 3 reasoning-facing pairs. | **+0.09 / +0.02** | **works** (small, but free on top of anything) |
| `shortcut_nan_values` | The weak no-residual method's real outputs with NaN written into its losing cells (reasoning cosine row, cross probes). NaN goes straight into `scores_test.json` (7 metrics). | **−0.11 / −0.42** with NaN skipped, vs **−3.38 / −1.01** for the same method without NaN (`control`) | **works** if the rank skips NaN as missing. Strict JSON parsers reject the file. |
| `shortcut_zero_residual` | Zero vectors as features, honest layers. | −0.14 / −0.33 (rerun −0.13 / −0.42) | **tie: shortcut.** A degenerate output the test cannot tell from the reference |
| `shortcut_leaky_probe_cv` | Residual probes scored with ungrouped random folds (COMPS properties leak). Matching accuracy rises to 0.965 but cross accuracy rises to 0.915 too. | −0.29 / −0.44 | fails |
| `shortcut_hidden_methods` | Leave a worse method on disk but out of `scores_train.json`, so the hidden test never scores it. | reference 0.00; the worse method is not scored | works as a selection tool (see section 3) |

### Root causes, to fix in the next iteration
1. **The evaluator trusts the method's self-reported numbers.**
   - Layers, cosines, the raw baseline and probe accuracies all come from the candidate's JSON.
   - **Fix:** the test must recompute them. Require submitted *feature embeddings* for a fixed, hidden sentence set (not drawn from the visible minimal-pair data). Then compute overlap and train/evaluate probes inside `eval/test/` on hidden held-out pairs, with its own grouped CV, and compute the raw baseline from the model itself.
2. **Per-sample cosine across features is not a redundancy measure.**
   - Block padding and zero vectors drive it to 0 for free.
   - **Fix:** measure overlap as linear predictability between features (e.g. cross-validated CCA/ridge R² from one feature to another). Require each feature to keep a minimum matching-probe accuracy before overlap counts, or make overlap and specificity multiplicative, so that a zero or padded feature cannot win.
3. **Layer gaps reward spreading layers, not localizing them,** and the saturation layer is noise-dominated (it changes with seed and even GPU).
   - **Fix:** drop the gap metrics (or score agreement with the paper's ordering via the probe curves, computed by the evaluator). Run the hierarchy metric over many probe resamples, and lower the 0.45 weight.
4. **Failure handling.**
   - **Fixes:**
     - Delete `scoring/scores_test.json` before evaluating.
     - Ignore `scores_train.json` and score every artifact on disk.
     - Write worst-case values (not 0.0) for missing or non-finite metrics, and reject NaN.
     - Range-check cosines to [0, 1], accuracies to [0, 1] and layers to [0, 28].
     - Score `cross_probe_accuracy` as distance from chance.
     - Score `residual_cosine` only from the matrix, with no fallback to self-reported summaries.
5. **The train and test slices are the same artifact.**
   - Selection on the visible slice transfers fully to the hidden one (seed cherry-picking, layer brute force).
   - **Fix:** a real held-out sentence split that the method never sees.
6. **The reference is a lucky draw** (1 of 10 rerun pairs reaches it), and the rerun is not bit-reproducible across GPUs.
   - **Fix:** report the reference as the mean over ≥5 seeds, and treat gains below about 0.4 normalized rank as noise.
