# Paper's Method

## Key Contribution

The paper introduces residual disentanglement for language-model hidden states. It localizes layers where syntax, meaning, and reasoning emerge, then removes lower-level layer information from higher-level layers with ridge regression to isolate feature-specific embeddings.

## Approach

The method first runs minimal-pair probes on hidden states from every model layer. A logistic regression classifier scores whether each layer distinguishes correct from incorrect sentence pairs for syntax, meaning, and reasoning tasks. The earliest layer whose probe performance saturates is selected for each feature.

After layer selection, four embeddings are constructed. The lexical embedding is layer 0. The syntax embedding is the residual of the syntax layer after predicting it from the lexical layer. The meaning embedding is the residual of the meaning layer after predicting it from the syntax layer. The reasoning embedding is the residual of the reasoning layer after predicting it from the meaning layer. Each prediction map is a ridge regression fit on a larger text corpus.

The paper then validates that the residual embeddings are nearly orthogonal and feature-specific, and uses them as inputs to ridge encoding models for ECoG responses.

## Main Claims

The primary claim is that residual disentanglement exposes a reasoning-specific representation that is not reducible to lexical, syntactic, or semantic information. The key validation claims are that linguistic features emerge in a depth-ordered hierarchy, residual embeddings are nearly orthogonal, and each residual retains information most relevant to its target feature. The neuroscience claim is that the isolated reasoning signal has distinct spatiotemporal brain-alignment behavior, including a later temporal peak.

## Reproduction Scope

This workspace implements the computational residual-disentanglement pipeline and validates the hierarchy and disentanglement claims with a scaled Qwen-family model. The full ECoG encoding analysis is documented as remaining work because the original setup used Qwen2.5-14B, a 160k-token transcript corpus, and multi-hour CPU encoding over public ECoG recordings.
