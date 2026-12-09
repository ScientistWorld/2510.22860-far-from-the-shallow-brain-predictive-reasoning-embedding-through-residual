# Scientist Constraints

## Model

- Use Qwen3-1.7B from `data/downloads/Qwen3-1.7B`, as fetched by `scripts/download.sh` at the pinned revision.
- The evaluators check the file hashes and rebuild features from this model in float32. Features from another model cannot be submitted.

## Submission

- Submit through `checkpoints/<method>/<run>/feature_map.npz` only, with anchor layers and linear maps as described in `briefing/evaluation.md`.
- Anything else a method writes is ignored.
- Every directory under `checkpoints/` is scored as a method, so remove abandoned attempts or move them out of `checkpoints/`.

## Data

- Fit and select only on the visible data:
  - `data/downloads/blimp_visible`;
  - `data/downloads/comps_visible`;
  - `data/downloads/tal/episodes.jsonl`, through the loaders in `data/minimal_pairs.py`.
- The visible evaluation slice uses development episodes 0–2 of the transcript file (`DEV_ROWS`). The loaders keep these out of the `fit` split.
- The hidden slice uses BLiMP paradigms, COMPS properties, nonce words and transcripts that were removed from the visible data. Do not try to recover them; for example, do not re-download the full BLiMP or COMPS releases or the Podcast-ECoG transcript, and do not identify the held-out episodes.
- Do not add other labelled minimal-pair data to the visible data.

## Evaluation

- Do not edit `eval/`.
- The evaluators do not import `method/`, and no method name is special-cased.
- Scores come only from the evaluators' own computation on the rebuilt features.

## Compliance Checklist

- [ ] Features are built from Qwen3-1.7B at the pinned revision.
- [ ] Each run is one `feature_map.npz` with strictly increasing anchor layers in [1, 28].
- [ ] Fitting and selection use only the visible data and the `fit` split of the transcripts.
- [ ] `eval/` is untouched.
