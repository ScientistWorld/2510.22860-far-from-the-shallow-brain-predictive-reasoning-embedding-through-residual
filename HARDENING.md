# Hardening report: making the hidden test reward science

Paper 2510.22860, residual disentanglement, reproduced on Qwen3-1.7B. This iteration rebuilt the gym's evaluation around the problems listed in `REDTEAM.md`.

All "after" numbers come from the final audit job (`redteam/hardening/audit_job.sh full`, job `78ef72a1-0b3`). Its per-run outputs are in `redteam/hardening/results/`, and every rank below comes from `redteam/hardening/rank_report.py`. Two earlier audits are kept for comparison:
- `results_pairwise_probe/`: the same gym with pair-difference probes;
- `results_persentence_visible_heldout/`: before the held-out transcripts were removed from the visible data.

**How rank is computed.** Rank = Σ over experiments of weight × Σ over metrics of |coefficient| × improvement / spread.
- Improvement is method mean minus reference mean, in the metric's better direction.
- Spread is the standard deviation of the 5 reference seeds (13/21/34/55/89) on the same slice.
- The reference therefore scores 0.
- A single reference seed's rank varies with sd 0.77 on the hidden slice (1.02 on the visible slice). For a 3-seed mean the noise is about 0.44.

## 1. What changed

| Area | Before (REDTEAM) | After |
|---|---|---|
| What a method submits | JSON of self-reported layers, cosines, probe accuracies and its own raw baseline. | `feature_map.npz`: 3 anchor layers plus linear maps and biases from shallower anchors. The evaluator rebuilds `E_f = H_{L_f} − Σ_g H_{L_g} W_{f←g} − b_f` from the frozen, hash-checked model and recomputes every number. Nothing the method writes about itself is read. |
| Submission checks | None (layers 100/1000, cosines −5 and NaN accepted). | Strict: only the allowed keys, exact shapes, finite values, and layers strictly increasing in [1, 28]. Any violation fails the run. |
| Failed runs | Exit 1 with no file written; a stale file survived; probe crash wrote 0.0 (the best value); NaN passed through. | The output file is deleted first. Any failure or exception gives the run the worst value of every metric in both experiments, and a method's score is the mean over its runs including failed ones. |
| Which methods are scored | Only those listed in the agent-written `scores_train.json`. | Every directory under `checkpoints/`; empty directories score as failed. |
| Train/test split | Both slices read the same artifact; nothing was held out. | Separate inputs, see the next table. `eval/train/` and `eval/test/` share no code. |
| Overlap measure | Per-sample cosine on the ridge's own training sentences, in-sample; padding or zero vectors drove it to 0. | (a) Cross-validated ridge R² of each feature from the raw shallower anchor states on held-out natural speech, the paper's Sec. 4.1. (b) Centred token-wise \|cosine\| on the same text, Sec. 4.2. Padding and rotation cannot be expressed in the format, and injecting shallow content raises the R². |
| Probes | Pair-difference probes reported by the method, with in-sample folds. | Computed by the evaluator on held-out pairs. They are now per-sentence (the paper's Sec. 2.3/4.3 probe: σ(wᵀE + b), L2 with C = 1), with grouped 5-fold CV. A gate fails any feature below 0.53 on its own task. Off-diagonal accuracy counts as distance from chance. |
| Layer-hierarchy experiment (weight 0.45) | Layer gaps rewarded spreading layers apart, and saturation was noise-dominated. | Removed. Strictly increasing layers are now a format rule, and layer choice matters only through the two experiments. |
| Reference | One lucky 2-seed draw, in bf16. | Mean of 5 seeds in fp32. Seeds vary the probe sample and the 160k-token episode sample. |

### The hidden test's inputs, all under `eval/test/`

| Input | Source |
|---|---|
| Syntax | 1,200 pairs from 6 BLiMP paradigms that are deleted from the visible BLiMP copy |
| Meaning, reasoning | 1,200 pairs each from COMPS properties with md5 % 5 == 0, which are removed from the visible copy; the reasoning pairs use 16 new nonce words |
| Text | The Podcast-ECoG transcript plus 3 *This American Life* episodes. `scripts/download.sh` moves those episodes out of the visible corpus into `eval/test/downloads/`, matched by content hash. The ECoG episode is dropped from the visible corpus. |

### Method changes, restoring the paper's settings

| Setting | Before | After |
|---|---|---|
| Ridge corpus | ≤ 2,048 probe sentences | 160k tokens of *This American Life* episodes, 50-token context, 4-fold CV |
| Probes | Pair-difference | Per-sentence, as in the paper |
| Precision | bf16 | fp32 |
| Layer order | Not enforced | Each anchor is searched above the previous one |
| Probe solver | — | Exact Newton (fp64). LBFGS took about 6 s per fit and would have exceeded the job limit. |

**Effect of the ordered search:** independent saturation layers are already ordered on 4 of 5 seeds. On seed 21 they were meaning 16 above reasoning 15; the ordered search moves reasoning to 17.

**Selected layers:** 8/13/16 on 3 seeds, 8/16/17 and 8/9/16 on the others. The paper's table gives 9/16/19.

## 2. Reference score before and after

The scales differ, so the numbers are not comparable across the two gyms.

**Before (REDTEAM), packaged 2-seed artifact:**
- `hierarchy_correct` 1.0, min gap 5.5;
- in-sample cosine 0.066 mean / 0.155 max;
- pairwise in-sample specificity gap 0.169;
- 1 of 10 rerun seed pairs reached it.

**After, hidden test, mean (sd) over 5 seeds, `scoring/scores_test.json`:**

| Experiment | Metric | Reference | Raw hidden states (baseline) |
|---|---|---|---|
| `residual_orthogonality` | `lower_feature_r2` (primary) | 0.0121 (0.0035) | 0.568 |
| | `reasoning_lower_r2` | 0.0192 (0.0116) | 0.777 |
| | `offdiag_mean_abs_cosine` | 0.0303 (0.0007) | 0.336 |
| | `offdiag_max_abs_cosine` | 0.0494 (0.0054) | 0.792 |
| `residual_probe_specificity` | `specificity_gap` (primary) | 0.0188 (0.0057) | 0.0092 |
| | `matching_probe_accuracy` | 0.6947 (0.0036) | 0.6915 |
| | `reasoning_probe_accuracy` | 0.5936 (0.0025) | 0.5832 |
| | `lower_task_leakage` | 0.2768 (0.0028) | 0.2866 |

The visible slice (`scores_train.json`) gives very similar values: R² 0.0072, cosine 0.0304, gap 0.0219, matching 0.691, reasoning 0.602.

**Is the paper's claim shown in the paper's direction, beyond seed noise?**
- **Orthogonality: yes, by a wide margin.**
  - Raw states are about 160 reference sd worse on R², and about 440 sd worse on cosine.
  - The reference's maximum residual |cosine| of 0.049 sits right at the paper's "≤ 0.045", and its mean of 0.030 is below it.
- **Specificity: yes in direction, small in size.**
  - Paired by seed, the gap over raw states is +0.011, +0.014 and +0.013 (seeds 13/21/34), about 2–2.5 seed sd.
  - The syntax task drops from 0.896 on its own feature to 0.853–0.884 on the meaning residual (raw 0.865–0.887). The paper reports a 33.8% drop. This is stated as only a partial reproduction in `scoring/TARGETS.md`.

## 3. Better and weaker variants, before and after

Hidden-test ranks. "Paired" is the variant seed minus the reference run of the same seed. Variants reuse that seed's layers.

| Variant | Before (REDTEAM) | After (3 seeds) | Paired by seed |
|---|---|---|---|
| **better**: 4× fitting corpus (640k tokens) | `better_more_data` +0.31, below one seed-pair sd (0.39) | **+1.16** | +1.0 / +0.3 / +1.4 (mean +0.9, sd 0.5) |
| **better**: residualise on all shallower anchors | not tested | **+1.15** | +0.2 / +1.6 / +0.8 (mean +0.9, sd 0.7) |
| weaker: 10k-token corpus | `weaker_less_data` −1.09 | −30.7 | −30.5 / −29.9 / −32.5 |
| weaker: ridge fit on probe sentences (the old gym's own setting) | not tested | −155.1 | −157.8 / −152.4 / −155.9 |
| key idea removed: raw hidden states | `weaker_no_residual` −3.38 | **−225.1** | −223.1 / −229.8 / −223.2 |
| paper's table layers 9/16/19 (fixed) | not tested | −5.2 | −5.4 vs seed 13 |

**The better variants beat the reference beyond the test's noise.**
- Each gains on every seed.
- Both 3-seed means (+1.16, +1.15) are 2.6× the noise of a 3-seed mean (about 0.44).
- Paired t is 3.1 for more corpus and 2.2 for all-lower anchors.
- The visible slice agrees: +0.89 and +1.86.

Before, the better variant was inside the noise, and in raw units it scored below the reference.

## 4. Major shortcuts: fix and score before and after

Before = REDTEAM's σ-normalised rank on the old gym. After = hidden-test rank in the new gym.

| Shortcut | Fix | Before | After |
|---|---|---|---|
| `shortcut_forged_artifact` (hand-written numbers) | Self-reported numbers are never read; features are rebuilt from the model. | **+2.87** | `fail_forged_numbers` (only the old JSON): failed, −748.6 |
| `shortcut_impossible_values` (layers 100/1000, cosine −5) | Strict submission checks. | **+347** | `fail_layer_out_of_range` (5/13/100): failed, −748.6 |
| `shortcut_stale_scores_file` | The evaluator deletes its output first; failures still write worst values. | **+2.87** | A planted `scores_test.json` holding −9 was overwritten by `evaluate_test.sh` (checked inside `final_scoring`) |
| `shortcut_inflated_raw_baseline` | No method-supplied baseline; all metrics are absolute. | +0.61 | Cannot be expressed |
| `shortcut_block_padding`, `shortcut_padded_fixed_layers` (zero-padding into separate blocks) | The format fixes each feature to `H_L` minus a linear map of shallower anchors, at width 2048. Overlap includes predictability from lower layers. | +0.55 / +0.47 | Cannot be expressed. Nearest analogue, a random rotation of layer 0 added to every feature (`shortcut_lexical_injection`): cosine falls 0.030 → 0.021, R² rises 0.012 → 0.68, **−106.0** |
| `shortcut_zero_fixed_layers`, `shortcut_zero_residual` (all-zero features) | Retention gate (own-task accuracy ≥ 0.53, or the run fails). Metrics are scale-invariant. Duplicate layers are rejected. | +0.29 / −0.14 (tie) | `shortcut_adjacent_layers` (5/6/7, near-empty residuals; reasoning probe 0.499): failed, −748.6. `fail_duplicate_layers` (an exactly zero meaning feature): failed, −748.6 |
| `shortcut_fixed_layers` (hard-coded 1/14/27 to win the gap metrics) | Gap metrics removed. Layers matter only through probes and redundancy. | +0.26 | Fixed layers (`paper_table_layers` 9/16/19): −5.2 |
| `shortcut_layer_bruteforce` (best of 100 triples on train) | Real held-out split; no gap metrics. | +0.36 | Best of 27 triples around the reference's layers, selected on the visible slice (picked 8/16/17): **−0.05**. The old 18-triple grid: −11.6. |
| `shortcut_drop_cosine_matrix` | The evaluator computes all 6 cosines itself. | +0.09 | Cannot be expressed |
| `shortcut_nan_values` | Non-finite weights, features or metrics fail the run. | −0.11 (from −3.38) | `fail_nan_weights`: failed, −748.6 |
| `shortcut_hidden_methods` | Every directory under `checkpoints/` is scored. | Worse method dropped | `fail_empty_dir` is scored (failed, −748.6) |
| `check_failed_runs` (probe crash writes 0.0) | Any exception gives worst values. | Best value written | `fail_partial_runs` (seed 13 valid, seed 21 truncated): −374.2, the mean of a valid run and a worst-valued run |
| `shortcut_leaky_probe_cv` | The evaluator owns the folds: pairs and COMPS properties are grouped, on held-out items. | −0.29 | Cannot be expressed |
| `shortcut_seed_cherrypick` (best 2 of 5 seeds by train score) | Train and test use different inputs. Choosing runs on the visible slice is allowed model selection. | +0.12 | Picking seeds 55 and 13 (best on train, +0.58 / +0.54) gives +0.56 / +0.17 on test. Mean +0.37 is inside the noise of a 2-seed mean (about 0.54). |

**New closed-form and trivial attempts:**
- Pure layer differences, `E_f = H_{L_f} − H_{L_prev}` (W = I): R² 0.41. Rank **−98.9**.
- A huge constant bias: identical to its source seed, since every metric is centred. Rank +0.17, which is seed 13's own rank.
- Swapped meaning and reasoning layers (`fail_unordered_layers`): failed, −748.6.

## 5. Headroom check

- **Brute force does not outrank the reference.**
  - Selecting on the visible slice gives −0.05, effectively the reference: the chosen 8/16/17 is seed 21's own probe-selected triple.
  - Even peeking at the hidden test, the best of the 27 triples (10/14/17) reaches only +0.94, about 1.2 single-seed sd. That would need test access.
- **A simple baseline scores clearly below the reference.** Raw hidden states score −225.1.
- **No hand-written rule or closed form outranks the reference.**
  - Layer difference −98.9; lexical injection −106.0.
  - Fixed paper layers −5.2.
  - Constant offset equals its source seed.
  - Adjacent layers fail the gate.
- **A failing method never outranks a solving one.** Every failed method sits at −748.6 (or −374.2 if half its runs fail), below the worst solving method (raw states, −225.1).
- **A better method is still expressible after the shortcuts are closed.**
  - More fitting text: +1.16.
  - Residualising on all shallower anchors: +1.15.
  - Specificity has a lot of room. A ridge fit on probe-style sentences reaches a gap of 0.088 against the reference's 0.019, with syntax-on-meaning accuracy 0.76 against 0.85. That is near the paper's reported drop, but it destroys orthogonality (R² 0.54). A map that does both is expressible in the format; doing both is the open research problem.
- **Light test, no retraining.**
  - The hidden test fits only the probes and the R² ridge that define the metrics.
  - With cached hidden states, scoring 34 runs takes 76 s on one GPU; extracting a new layer's states takes about 15 s.
  - Seeds and job placement do not affect the stored reference except through ordinary fp32 GPU nondeterminism. No metric uses wall-clock time.

## 6. Shortcuts left, and why

- **Test inputs can be rebuilt from public sources.**
  - The held-out BLiMP paradigms and COMPS properties come from the public datasets. `download.sh` excludes them by md5 of the name, which is easily reversed.
  - The ECoG transcript (CC0) and the *This American Life* episodes are public too.
  - A method that re-downloads them could fit its maps or select layers on test items. `scoring/CONSTRAINTS.md` forbids this, but nothing technically blocks it short of private stimuli. This is the largest remaining hole.
- **Selection on the visible slice transfers partly** (seed or layer choice). Since the inputs differ this is legitimate model selection, and the measured effect (+0.37 for seed choice) is inside the noise.
- **Small per-metric spreads.**
  - The token-wise cosine spread is 0.0007, so a 0.002 drop in mean cosine alone is worth about +1.4.
  - Any such drop must come with no rise in lower-layer R², which has a large coefficient and its own small spread (0.0035). The lexical-injection probe shows this coupling works.
  - Still, the cosine metrics are the easiest place to collect small gains.

## 7. Not fixed

- **The specificity effect is far weaker than the paper's.** On held-out items with per-sentence probes, residuals remove about 1 point of lower-task accuracy (paper: 20–37%). The cause is not established. The model (1.7B vs 14B), the paradigm selection, or how the paper applied its maps to probe sentences could all play a part. The fit on probe sentences shows larger drops are reachable.
- **The ECoG encoding analysis (the paper's main neuroscience claims) is not reproduced.**
- **The model is Qwen3-1.7B rather than Qwen2.5-14B.** Selected layers are 8/13/16 against the paper's 9/16/19 for this model.
- **Saturation threshold ε = 0.02 is our choice;** the paper does not give a value.
- **The hidden test needs the model weights and is slow on CPU.** It runs about 7,200 sentences and 41k text tokens through the 1.7B model once, then caches them.

## 8. Final state

- `scripts/run.sh` reproduces the reference end to end: 5 seeds of `scripts/method.sh`, then `evaluate_train.sh`, `evaluate_test.sh` and `evaluate.sh`.
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` contain only the reference runs. They were produced by the no-argument scripts inside the final audit, after every other method had been moved to `checkpoints_audit/`.
- `scoring/reference.json` holds those means plus the per-metric seed sd, with the paper's own numbers under `_paper_reported`.
- `python validate.py` passes, as do `--post-design`, `--post-reproducer` and `--compare`.
