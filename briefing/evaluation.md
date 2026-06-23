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
