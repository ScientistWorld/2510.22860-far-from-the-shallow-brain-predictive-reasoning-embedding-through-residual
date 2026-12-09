# Evaluation Targets

Both experiments are scored on the hidden slice (`scripts/evaluate_test.sh`, run by the gym with no arguments) and on the visible slice (`scripts/evaluate.sh` / `scripts/evaluate_train.sh`). Each scores every method under `checkpoints/`. The reference numbers below are the mean of 5 seeds of the paper's method on the hidden slice. Experiment weights are 0.5 / 0.5; the metric coefficients are in `scoring/reference.json`.

## residual_orthogonality (weight 0.5): the paper's main validation claim (Sec. 4.1–4.2)

On held-out natural speech, features should not be linearly redundant with the shallower layers, and should be near-orthogonal token by token.

| metric | direction | reference (sd over seeds) | raw hidden states (baseline) |
|---|---|---|---|
| `lower_feature_r2` (primary) | lower | 0.0128 (0.0033) | 0.568 |
| `reasoning_lower_r2` | lower | 0.0198 (0.0116) | 0.777 |
| `offdiag_mean_abs_cosine` | lower | 0.0303 (0.0007) | 0.336 |
| `offdiag_max_abs_cosine` | lower | 0.0493 (0.0054) | 0.792 |

**Reproduced.** The paper reports residual |cosine| ≤ 0.045 against about 0.75 for hidden states (Qwen2.5-14B, uncentred). The gym gets a mean of 0.030 and a maximum of 0.049, against 0.34 and 0.79 for raw states.

## residual_probe_specificity (weight 0.5): the paper's probing claim (Sec. 4.3)

On held-out minimal pairs, per-sentence probes should keep each feature's own task and lose lower-level tasks on higher-level features.

| metric | direction | reference (sd over seeds) | raw hidden states |
|---|---|---|---|
| `specificity_gap` (primary) | higher | 0.0173 (0.0045) | 0.0092 |
| `matching_probe_accuracy` | higher; constraint | 0.6949 (0.0024) | 0.6915 |
| `reasoning_probe_accuracy` | higher; constraint | 0.5958 (0.0050) | 0.5832 |
| `lower_task_leakage` | lower | 0.2777 (0.0033) | 0.2866 |

**Gate:** any task below 0.53 accuracy on its own feature fails the run, and the run then gets the worst value of every metric in both experiments.

**Reproduced in direction only.** The paper reports off-diagonal drops of 33.8%, 36.8% and 19.4%. Here, on held-out items:
- The syntax task falls from 0.896 on the syntax feature to 0.85–0.89 on the meaning feature and 0.86–0.88 on the reasoning feature.
- The meaning task falls from 0.59–0.61 to 0.58–0.61.
- The paired gap over raw states is +0.007 to +0.011 on every seed.

So the reference keeps its own-task information, but removes far less lower-level information than the paper reports. There is room above the reference.

## Rank

Rank = Σ over experiments of weight × Σ over metrics of |coefficient| × (improvement over the reference mean, in the better direction) / (reference sd). A single reference seed's rank varies with sd 0.41 on the hidden slice.
