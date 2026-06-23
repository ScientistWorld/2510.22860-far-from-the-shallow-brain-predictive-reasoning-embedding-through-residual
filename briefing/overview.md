# Overview

- **Paper ID:** 2510.22860
- **Title:** Far from the Shallow: Brain-Predictive Reasoning Embedding through Residual Disentanglement
- **Domain:** Computational neuroscience / language-model interpretability
- **TL;DR:** The paper separates lexical, syntactic, semantic, and reasoning information in LLM hidden states so deeper reasoning signals can be studied without shallow linguistic confounds.

## Short Summary

The paper argues that full LLM hidden states are too entangled for clean brain-encoding analysis because shallow linguistic features dominate linear prediction. It identifies feature-specific layers using minimal-pair probes, then constructs residual embeddings by regressing lower-level layers out of higher-level layers. The resulting embeddings are validated by orthogonality and probing, then used to model ECoG responses during natural speech comprehension.

## Key Results

- Qwen2.5-14B shows ordered feature saturation at syntax layer 6, meaning layer 20, and reasoning layer 30.
- Qwen3-1.7B, the scaled model used here, is reported with syntax layer 9, meaning layer 16, and reasoning layer 19.
- Residual embeddings reduce off-diagonal cosine overlap to at most 0.045, while raw hidden states can show much larger overlap.
