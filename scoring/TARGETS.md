# Evaluation Targets

Both experiments are scored on the hidden slice (`scripts/evaluate_test.sh`, run by the gym with no arguments) and on the visible slice (`scripts/evaluate.sh` / `scripts/evaluate_train.sh`). Each scores every method under `checkpoints/`. The reference numbers below are the mean of 5 seeds of the paper's method on the hidden slice. Experiment weights are 0.5 / 0.5; the metric coefficients are in `scoring/reference.json`.

## residual_orthogonality (weight 0.5): the paper's main validation claim (Sec. 4.1–4.2)

On held-out natural speech, features should not be linearly redundant with the shallower layers, and should be near-orthogonal token by token.

| metric | direction | reference (sd over seeds) | raw hidden states (baseline) |
|---|---|---|---|
| `lower_feature_r2` (primary) | lower | 0.0121 (0.0035) | 0.568 |
| `reasoning_lower_r2` | lower | 0.0192 (0.0116) | 0.777 |
| `offdiag_mean_abs_cosine` | lower | 0.0303 (0.0007) | 0.336 |
| `offdiag_max_abs_cosine` | lower | 0.0494 (0.0054) | 0.792 |

**Reproduced.** The paper reports residual |cosine| ≤ 0.045 against about 0.75 for hidden states (Qwen2.5-14B, uncentred). The gym gets a mean of 0.030 and a maximum of 0.049, against 0.34 and 0.79 for raw states.

## residual_probe_specificity (weight 0.5): the paper's probing claim (Sec. 4.3)

On held-out minimal pairs, per-sentence probes should keep each feature's own task and lose lower-level tasks on higher-level features.

| metric | direction | reference (sd over seeds) | raw hidden states |
|---|---|---|---|
| `specificity_gap` (primary) | higher | 0.0188 (0.0057) | 0.0092 |
| `matching_probe_accuracy` | higher; constraint | 0.6947 (0.0036) | 0.6915 |
| `reasoning_probe_accuracy` | higher; constraint | 0.5936 (0.0025) | 0.5832 |
| `lower_task_leakage` | lower | 0.2768 (0.0028) | 0.2866 |

**Gate:** any task below 0.53 accuracy on its own feature fails the run, and the run then gets the worst value of every metric in both experiments.

**Reproduced in direction only.** The paper reports off-diagonal drops of 33.8%, 36.8% and 19.4%. Here, on held-out items:
- The syntax task falls from 0.896 on the syntax feature to 0.853–0.884 on the meaning feature (raw states 0.865–0.887) and 0.861–0.879 on the reasoning feature (raw 0.875–0.887).
- The meaning task gives 0.58–0.61 on both the meaning and the reasoning features.
- The gap over raw states, paired by seed, is +0.011 to +0.014 on every seed, about 2–2.5× the reference's seed sd.

So the reference keeps its own-task information, but removes far less lower-level information than the paper reports. There is room above the reference.

## Rank

Rank = Σ over experiments of weight × Σ over metrics of |coefficient| × (improvement over the reference mean, in the better direction) / (reference sd). A single reference seed's rank varies with sd 0.77 on the hidden slice.
