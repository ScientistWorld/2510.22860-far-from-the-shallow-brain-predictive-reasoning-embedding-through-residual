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
