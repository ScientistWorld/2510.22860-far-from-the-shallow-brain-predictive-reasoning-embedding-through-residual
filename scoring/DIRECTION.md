# Research Direction

## Research Problem

This benchmark studies how to isolate distinct linguistic and reasoning-related components inside language-model representations. The central question is whether deeper inferential information can be exposed without being dominated by lower-level lexical, syntactic, or surface-meaning signals.

## Allowed Direction

Future work should improve representation separation and validation for layer-wise language-model hidden states. Strong submissions should preserve the benchmark's four feature groups and demonstrate both useful task signal and reduced cross-feature overlap.

## Approach Scope

Scientists may change localization criteria, separation objectives, regularization, corpus sampling, or validation statistics as long as the output remains a set of feature-specific representations for lexical, syntactic, semantic, and reasoning-related information.

## Out of Bounds

- Replacing the task with end-to-end classification that never constructs feature-specific embeddings.
- Using generated labels or hardcoded layer numbers as the final answer without probing hidden states.
- Switching to a different representation source, such as sentence-transformer embeddings or API model outputs, that bypasses layer-wise hidden-state analysis.
- Treating high task accuracy alone as success while ignoring feature overlap constraints.
