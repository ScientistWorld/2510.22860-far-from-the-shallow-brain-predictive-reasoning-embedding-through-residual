"""Evaluate residual-reasoning artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _diag_and_offdiag(probe: dict[str, dict[str, float]]) -> tuple[float, float, float]:
    tasks = ["syntax", "meaning", "reasoning"]
    diag = []
    offdiag = []
    for task in tasks:
        for feature, value in probe.get(task, {}).items():
            if feature == task:
                diag.append(float(value))
            else:
                offdiag.append(float(value))
    diag_mean = sum(diag) / len(diag) if diag else 0.0
    offdiag_mean = sum(offdiag) / len(offdiag) if offdiag else 0.0
    return diag_mean, offdiag_mean, diag_mean - offdiag_mean


def _method_name(artifact: dict, index: int) -> str:
    if index == 0:
        return "residual_disentanglement"
    seed = artifact.get("seed")
    if seed is None:
        return f"residual_disentanglement_run{index + 1}"
    return f"residual_disentanglement_seed{seed}"


def _evaluate_one(artifact: dict, method_name: str) -> dict:
    layers = artifact["layers"]
    hierarchy_correct = int(layers["lexicon"] < layers["syntax"] < layers["meaning"] < layers["reasoning"])
    syntax_meaning_gap = layers["meaning"] - layers["syntax"]
    meaning_reasoning_gap = layers["reasoning"] - layers["meaning"]
    _, _, specificity_gap = _diag_and_offdiag(artifact["feature_probe"])

    return {
        "experiments": {
            "scaled_qwen_layer_hierarchy": {
                "results": {
                    method_name: {
                        "syntax_layer": layers["syntax"],
                        "meaning_layer": layers["meaning"],
                        "reasoning_layer": layers["reasoning"],
                        "hierarchy_correct": hierarchy_correct,
                        "syntax_meaning_gap": syntax_meaning_gap,
                        "meaning_reasoning_gap": meaning_reasoning_gap,
                    }
                }
            },
            "residual_orthogonality": {
                "results": {
                    f"raw_hidden_states_{method_name}": {
                        "offdiag_mean_abs_cosine": artifact["raw_offdiag_mean_abs_cosine"],
                        "offdiag_max_abs_cosine": artifact["raw_offdiag_max_abs_cosine"],
                    },
                    method_name: {
                        "offdiag_mean_abs_cosine": artifact["residual_offdiag_mean_abs_cosine"],
                        "offdiag_max_abs_cosine": artifact["residual_offdiag_max_abs_cosine"],
                    },
                }
            },
            "residual_probe_specificity": {
                "results": {
                    method_name: {
                        "specificity_gap": specificity_gap,
                    }
                }
            },
        }
    }


def evaluate(artifacts: list[dict]) -> dict:
    merged = {"experiments": {}}
    for index, artifact in enumerate(artifacts):
        name = _method_name(artifact, index)
        partial = _evaluate_one(artifact, name)
        for experiment, payload in partial["experiments"].items():
            bucket = merged["experiments"].setdefault(experiment, {"results": {}})
            bucket["results"].update(payload["results"])

    # Keep the original method names for the first run so automated comparison
    # lines up with reference.json.
    orth = merged["experiments"]["residual_orthogonality"]["results"]
    if "raw_hidden_states_residual_disentanglement" in orth:
        orth["raw_hidden_states"] = orth.pop("raw_hidden_states_residual_disentanglement")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        action="append",
        default=None,
        help="Path to a method artifact produced by scripts/method.sh. May be provided multiple times.",
    )
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    artifact_paths = [Path(path) for path in (args.artifact or ["checkpoints/residual_disentanglement/residual_results.json"])]
    for artifact_path in artifact_paths:
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing method artifact: {artifact_path}")

    scores = evaluate([_load(path) for path in artifact_paths])
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
