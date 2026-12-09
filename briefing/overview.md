# Overview

- **Paper ID:** 2510.22860
- **Title:** Far from the Shallow: Brain-Predictive Reasoning Embedding through Residual Disentanglement
- **Domain:** Computational neuroscience / language-model interpretability
- **TL;DR:** Separate lexical, syntactic, semantic and reasoning information in LLM hidden states, so that deeper reasoning signals can be studied without shallow linguistic confounds.

## Short Summary

The paper argues that full LLM hidden states are too entangled for clean brain-encoding analysis, because shallow linguistic features dominate linear prediction. It builds four feature-specific embeddings from a frozen LLM, validates that they are near-orthogonal and feature-specific, and uses them to model ECoG responses during natural speech comprehension.

## Key Results (paper)

- Qwen2.5-14B: features saturate at syntax layer 6, meaning layer 20 and reasoning layer 30. Qwen3-1.7B, the model used here, is reported at 9/16/19.
- Off-diagonal |cosine| among the embeddings is at most 0.045, against about 0.75 among raw hidden states.
- Lower-level probes drop on higher-level embeddings by 33.8%, 36.8% and 19.4%.
- The isolated reasoning embedding predicts ECoG variance that other features do not, peaking around 350–400 ms.

## This gym

Two experiments, both scored on held-out inputs by evaluators that rebuild every feature from the frozen Qwen3-1.7B:

- `residual_orthogonality`: redundancy with shallower layers and token-wise overlap on held-out natural speech.
- `residual_probe_specificity`: per-sentence minimal-pair probes on held-out paradigms and properties.

The ECoG analysis is not part of the gym.
