# Experiment Overview

## scaled_qwen_layer_hierarchy

Tests whether a system can identify a depth-ordered progression of linguistic and inferential information in a Qwen-family language model. The purpose is to verify that deeper reasoning-related information is localized later than syntax and meaning under the same probing setup.

## residual_orthogonality

Tests whether the submitted feature spaces are separated from one another instead of all reflecting the same entangled hidden-state signal. This is the main constraint target: a system should not improve by keeping high overlap among features.

## residual_probe_specificity

Tests whether submitted feature representations retain task-relevant information. A useful representation set should make each feature more predictive for its matching diagnostic task than for unrelated tasks.
