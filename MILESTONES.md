# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 18:47] - core_claim
- Prepared a follow-up two-seed run to test stability beyond the minimum setting.
- Added multi-artifact evaluation support while preserving the original reference-matched method names for the first run.

### [2026-06-23 21:28] - core_claim_plus
- Completed a second grouped-CV seed with the same Qwen3-1.7B scale and residual-corpus size.
- Both seeds reproduced the ordered syntax-meaning-reasoning layer hierarchy.
- The seed-21 run matched the paper's residual orthogonality bound closely: residual max cosine 0.044 versus reference 0.045.
- Aggregated two-seed scores validate against `reference.json`.

## Stop Justification
- Completed a reusable scaled reproduction of the paper's computational residual-disentanglement pipeline at `core_claim_plus`.
- Full ECoG encoding and Qwen2.5-14B reproduction remain out of scope for this packaged scaled gym because they require the original multi-GPU/model-scale and neural recording workflow.
