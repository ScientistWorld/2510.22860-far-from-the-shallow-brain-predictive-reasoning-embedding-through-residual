# Research Direction

## Research Problem

This benchmark studies how to isolate distinct linguistic and reasoning-related components inside language-model representations. The central question is whether deeper inferential information can be exposed without being dominated by lower-level lexical, syntactic, or surface-meaning signals.

## Core Contribution

The paper's contribution is a layer-localized representation separation pipeline: identify where linguistic features emerge and construct feature-specific embeddings that reduce lower-level confounds. Future work should improve this same kind of feature separation and validation.

## Approach Scope

Scientists should work on representation disentanglement for language-model hidden states. They may change feature-selection criteria, linear regularization, residual-map fitting details, corpus sampling, or validation statistics as long as the output remains a set of feature-specific embeddings for lexicon, syntax, meaning, and reasoning.

## Out of Bounds

- Replacing the task with end-to-end classification that never constructs feature-specific embeddings.
- Using generated labels or hardcoded layer numbers as the final answer without probing hidden states.
- Switching to a different representation source, such as sentence-transformer embeddings or API model outputs, that bypasses layer-wise hidden-state analysis.
- Treating high task accuracy alone as success while ignoring feature overlap constraints.
