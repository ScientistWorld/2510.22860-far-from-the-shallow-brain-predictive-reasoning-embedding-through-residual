# Evaluation

## Metrics

The benchmark measures three properties:

- `hierarchy_correct`: whether selected feature layers follow the expected order, with lexical before syntax, syntax before meaning, and meaning before reasoning. Higher is better.
- `offdiag_mean_abs_cosine` and `offdiag_max_abs_cosine`: average and worst-case absolute cosine overlap among the four feature representations. Lower is better because overlap indicates entanglement.
- `diagonal_probe_accuracy`, `offdiagonal_probe_accuracy`, and `specificity_gap`: task probes should work best on the matching feature and worse on non-matching features. Higher diagonal accuracy and higher specificity gap are better.

## Baselines and Targets

The paper reports Qwen3-1.7B saturation layers of syntax 9, meaning 16, and reasoning 19. It also reports that raw hidden states can have high overlap, with meaning and reasoning hidden states reaching 0.751 mean absolute cosine similarity, while residual feature embeddings have off-diagonal similarity no greater than 0.045.

## Evaluation Protocol

Run `scripts/method.sh` to produce `checkpoints/residual_disentanglement/residual_results.json`. Then run `scripts/evaluate.sh`, which reads that artifact and writes `scoring/scores.json`. The evaluator imports only `eval/` code and does not call into `method/`, so any future method that writes the same artifact fields can be scored without changing the evaluation script.
