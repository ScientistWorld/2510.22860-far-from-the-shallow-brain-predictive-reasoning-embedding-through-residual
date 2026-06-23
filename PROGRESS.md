# Progress

## What Works

- Paper analysis is complete enough to identify the computational reproduction target.
- `data/minimal_pairs.py` provides method-agnostic syntax, meaning, reasoning, and residual-corpus examples.
- `method/residual_disentanglement.py` implements hidden-state extraction, minimal-pair probing, saturation-layer selection, ridge residual construction, orthogonality metrics, and residual probe validation.
- `eval/evaluate_residuals.py` reads method artifacts and writes `scoring/scores.json` without importing from `method/`.
- Scripts and container setup are prepared for a GPU test job.
- Audit found and fixed one integrity issue: saturation layers are now selected independently instead of forcing the target hierarchy during selection.

## Results

No real model run has completed yet. A local dummy-artifact smoke test verified the evaluator output format only; those dummy scores were deleted before submission.

Latest lightweight checks on 2026-06-23:

- `python -m py_compile data/minimal_pairs.py eval/evaluate_residuals.py method/residual_disentanglement.py`
- `python validate.py --reference-only`

## Remaining

- Run the compute job to produce real Qwen3-1.7B residual-disentanglement artifacts.
- Inspect `scoring/scores.json` after the job and decide whether the metrics support `method_runs` or `core_claim`.
- If the reduced setting is too noisy, increase `LIMIT_PER_TASK` and `RESIDUAL_CORPUS_SIZE` in `scripts/run.sh` and resubmit.
- Full ECoG encoding remains a larger extension.

## Issues

- The original Qwen2.5-14B experiment used four L40 GPUs for hidden-state extraction. This workspace uses Qwen3-1.7B from the paper's appendix to fit the available two-GPU limit.
- COMPS data is downloaded for provenance, but the first reduced job uses tracked COMPS-style fixtures because the public repository is organized around generated result files and scripts rather than a small ready-to-load JSONL benchmark.
- A previous version of the reproduction selected later feature layers with monotonic ordering constraints. That made `hierarchy_correct` partially tautological. The selector has been corrected so the run itself must establish the ordering.

## Deviations from Paper

- **Model scale:** The paper's main neural analysis uses Qwen2.5-14B. This reproduction uses Qwen3-1.7B, a Qwen-family model reported in the paper's Appendix Table 1, because Qwen2.5-14B exceeds the practical memory budget for an initial single-job reproduction.
- **Dataset scale:** The paper uses tens of thousands of probing pairs and a 160k-token podcast corpus for residual ridge training. The initial job uses fewer pairs and a smaller residual corpus to smoke-test the exact computational procedure within the test-node budget.
- **Meaning/reasoning fixtures:** The reduced meaning and reasoning probes use COMPS-style local minimal pairs with the same property-inheritance and nonce-word inference structure. This substitutes for the full COMPS extraction only at the data scale/format level; the residual-disentanglement algorithm is unchanged.
