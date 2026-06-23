# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-23 15:10] - none
- Read the paper and identified the core method: layer-wise minimal-pair probing followed by ridge residualization of lower-level hidden states out of higher-level hidden states.
- Implemented a scaled Qwen-family reproduction pipeline and prepared the first compute job, but no method artifact from a real model run has completed yet.

### [2026-06-23 15:22] - none
- Audited the existing implementation and confirmed it contains the paper's actual computational steps rather than a surrogate model.
- Fixed the saturation-layer selector so syntax, meaning, and reasoning layers are selected independently; the layer-hierarchy metric can now fail honestly instead of being forced by construction.
- Re-ran lightweight validation: Python compilation and `python validate.py --reference-only` pass.

## Stop Justification
