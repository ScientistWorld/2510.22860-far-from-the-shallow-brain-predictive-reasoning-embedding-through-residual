# Progress

## What Works

- Paper analysis is complete enough to identify the computational reproduction target.
- `data/minimal_pairs.py` provides method-agnostic syntax, meaning, reasoning, and residual-corpus examples.
- `method/residual_disentanglement.py` implements hidden-state extraction, minimal-pair probing, saturation-layer selection, ridge residual construction, orthogonality metrics, and residual probe validation.
- `eval/evaluate_residuals.py` reads method artifacts and writes `scoring/scores.json` without importing from `method/`.
- Scripts and container setup are prepared for a GPU test job.
- Audit found and fixed one integrity issue: saturation layers are now selected independently instead of forcing the target hierarchy during selection.

## Results

The first real Qwen3-1.7B run completed successfully with `LIMIT_PER_TASK=48` and `RESIDUAL_CORPUS_SIZE=192`.

- Layer hierarchy did not reproduce: syntax 7, meaning 1, reasoning 16, `hierarchy_correct=0`.
- Residual orthogonality reproduced strongly: raw max off-diagonal cosine 0.709 versus residual max 0.039.
- Residual probe specificity was positive but smaller than the paper-derived reference: `specificity_gap=0.108` versus 0.300.

This establishes `method_runs`, not `core_claim`. The failure mode is data quality/noise in the reduced meaning diagnostic, not an execution failure.

Latest lightweight checks on 2026-06-23:

- `python -m py_compile data/minimal_pairs.py eval/evaluate_residuals.py method/residual_disentanglement.py`
- `python validate.py --reference-only`

## Remaining

- Run the compute job to produce real Qwen3-1.7B residual-disentanglement artifacts.
- Inspect `scoring/scores.json` after the job and decide whether the metrics support `method_runs` or `core_claim`.
- Re-run with real COMPS stimuli instead of repeated local meaning/reasoning fixtures, using `LIMIT_PER_TASK=128` and `RESIDUAL_CORPUS_SIZE=512`.
- Full ECoG encoding remains a larger extension.

## Issues

- The original Qwen2.5-14B experiment used four L40 GPUs for hidden-state extraction. This workspace uses Qwen3-1.7B from the paper's appendix to fit the available two-GPU limit.
- COMPS data is downloaded for provenance, but the first reduced job uses tracked COMPS-style fixtures because the public repository is organized around generated result files and scripts rather than a small ready-to-load JSONL benchmark.
- A previous version of the reproduction selected later feature layers with monotonic ordering constraints. That made `hierarchy_correct` partially tautological. The selector has been corrected so the run itself must establish the ordering.
- The completed reduced run showed that repeated local COMPS-style fixtures make the meaning task too easy at shallow layers. The loader now uses real COMPS generated stimuli from the downloaded repository when available.

## Deviations from Paper

- **Model scale:** The paper's main neural analysis uses Qwen2.5-14B. This reproduction uses Qwen3-1.7B, a Qwen-family model reported in the paper's Appendix Table 1, because Qwen2.5-14B exceeds the practical memory budget for an initial single-job reproduction.
- **Dataset scale:** The paper uses tens of thousands of probing pairs and a 160k-token podcast corpus for residual ridge training. The initial job uses fewer pairs and a smaller residual corpus to smoke-test the exact computational procedure within the test-node budget.
- **Meaning/reasoning fixtures:** The reduced meaning and reasoning probes use COMPS-style local minimal pairs with the same property-inheritance and nonce-word inference structure. This substitutes for the full COMPS extraction only at the data scale/format level; the residual-disentanglement algorithm is unchanged.
