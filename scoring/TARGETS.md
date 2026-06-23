# Evaluation Targets

## Primary: scaled_qwen_layer_hierarchy

Tests whether feature localization follows the expected progression from shallow language features to deeper reasoning features.

- **Metric**: `hierarchy_correct` (higher is better)
- **Secondary metrics**: `syntax_meaning_gap`, `meaning_reasoning_gap` (higher is better)
- **How to run**: `bash scripts/method.sh && bash scripts/evaluate.sh`

## Constraint: residual_orthogonality

Tests whether the produced feature representations are separated rather than highly overlapping.

- **Metric**: `offdiag_max_abs_cosine` (lower is better)
- **Secondary metric**: `offdiag_mean_abs_cosine` (lower is better)
- **How to run**: `bash scripts/evaluate.sh checkpoints/residual_disentanglement/residual_results.json`

## Ablation: residual_probe_specificity

Tests whether the separated feature representations remain more predictive for their matching task than for non-matching tasks.

- **Metric**: `specificity_gap` (higher is better)
- **Secondary metrics**: `diagonal_probe_accuracy` (higher is better), `offdiagonal_probe_accuracy` (lower is better)
- **How to run**: `bash scripts/evaluate.sh checkpoints/residual_disentanglement/residual_results.json`
