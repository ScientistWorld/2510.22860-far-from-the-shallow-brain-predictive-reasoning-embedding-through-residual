"""Held-out test-slice evaluator for residual-disentanglement artifacts.

This evaluator is independent from eval/train/. It reads the same method
artifacts but scores upper-hierarchy and reasoning-facing residual checks that
are intended to reveal methods over-tuned to the visible train slice.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_GLOB = "checkpoints/**/residual_results.json"

ORTHOGONALITY_PAIRS = [
    ("lexicon", "reasoning"),
    ("syntax", "reasoning"),
    ("meaning", "reasoning"),
]
PROBE_OFFDIAG_PAIRS = [
    ("syntax", "reasoning"),
    ("meaning", "syntax"),
    ("reasoning", "meaning"),
]
TASKS = ["syntax", "meaning", "reasoning"]


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _discover_artifacts() -> list[Path]:
    return sorted(ROOT.glob(DEFAULT_ARTIFACT_GLOB))


def _method_name(path: Path, artifact: dict) -> str:
    explicit = artifact.get("method_name")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    name = path.parent.name or path.stem
    return re.sub(r"[-_]seed\d+$", "", name)


def _method_names_from_train_scores(path: Path) -> list[str]:
    scores = _load(path)
    names: set[str] = set()
    for experiment in scores.get("experiments", {}).values():
        if not isinstance(experiment, dict):
            continue
        for method in experiment.get("results", {}):
            if method != "raw_hidden_states" and not method.startswith("_"):
                names.add(method)
    return sorted(names)


def _artifacts_for_methods(method_names: list[str]) -> list[Path]:
    grouped: dict[str, list[Path]] = {}
    for path in _discover_artifacts():
        artifact = _load(path)
        grouped.setdefault(_method_name(path, artifact), []).append(path)

    missing = [name for name in method_names if name not in grouped]
    if missing:
        raise FileNotFoundError(
            "Missing artifacts for train-scored methods: " + ", ".join(missing)
        )

    paths: list[Path] = []
    for name in method_names:
        paths.extend(sorted(grouped[name]))
    return paths


def _matrix_value(matrix: dict, left: str, right: str) -> float:
    if left in matrix and right in matrix[left]:
        return float(matrix[left][right])
    if right in matrix and left in matrix[right]:
        return float(matrix[right][left])
    raise KeyError(f"Missing matrix cell {left}/{right}")


def _offdiag_stats(matrix: dict | None, pairs: list[tuple[str, str]], fallback_mean: float, fallback_max: float) -> tuple[float, float]:
    if not isinstance(matrix, dict):
        return float(fallback_mean), float(fallback_max)
    values = [_matrix_value(matrix, left, right) for left, right in pairs]
    return float(sum(values) / len(values)), float(max(values))


def _specificity_gap(probe: dict[str, dict[str, float]]) -> float:
    diag = [float(probe[task][task]) for task in TASKS if task in probe and task in probe[task]]
    offdiag = [
        float(probe[task][feature])
        for task, feature in PROBE_OFFDIAG_PAIRS
        if task in probe and feature in probe[task]
    ]
    if not diag or not offdiag:
        return 0.0
    return float(sum(diag) / len(diag) - sum(offdiag) / len(offdiag))


def _probe_stats(probe: dict[str, dict[str, float]]) -> dict[str, float]:
    diag = [float(probe[task][task]) for task in TASKS if task in probe and task in probe[task]]
    offdiag = [
        float(probe[task][feature])
        for task, feature in PROBE_OFFDIAG_PAIRS
        if task in probe and feature in probe[task]
    ]
    if not diag or not offdiag:
        return {
            "matching_probe_accuracy": 0.0,
            "cross_probe_accuracy": 0.0,
            "worst_case_specificity_gap": 0.0,
        }
    return {
        "matching_probe_accuracy": float(sum(diag) / len(diag)),
        "cross_probe_accuracy": float(sum(offdiag) / len(offdiag)),
        "worst_case_specificity_gap": float(min(diag) - max(offdiag)),
    }


def _evaluate_one(artifact: dict) -> dict:
    layers = artifact["layers"]
    upper_hierarchy_correct = int(layers["syntax"] < layers["meaning"] < layers["reasoning"])
    syntax_meaning_gap = layers["meaning"] - layers["syntax"]
    meaning_reasoning_gap = layers["reasoning"] - layers["meaning"]

    raw_mean, raw_max = _offdiag_stats(
        artifact.get("raw_cosine"),
        ORTHOGONALITY_PAIRS,
        artifact["raw_offdiag_mean_abs_cosine"],
        artifact["raw_offdiag_max_abs_cosine"],
    )
    residual_mean, residual_max = _offdiag_stats(
        artifact.get("residual_cosine"),
        ORTHOGONALITY_PAIRS,
        artifact["residual_offdiag_mean_abs_cosine"],
        artifact["residual_offdiag_max_abs_cosine"],
    )
    probe_stats = _probe_stats(artifact["feature_probe"])

    return {
        "scaled_qwen_layer_hierarchy": {
            "syntax_layer": layers["syntax"],
            "meaning_layer": layers["meaning"],
            "reasoning_layer": layers["reasoning"],
            "hierarchy_correct": upper_hierarchy_correct,
            "syntax_meaning_gap": syntax_meaning_gap,
            "meaning_reasoning_gap": meaning_reasoning_gap,
            "min_hierarchy_gap": min(syntax_meaning_gap, meaning_reasoning_gap),
        },
        "residual_orthogonality": {
            "raw_hidden_states": {
                "offdiag_mean_abs_cosine": raw_mean,
                "offdiag_max_abs_cosine": raw_max,
            },
            "candidate_method": {
                "offdiag_mean_abs_cosine": residual_mean,
                "offdiag_max_abs_cosine": residual_max,
                "orthogonality_gain": raw_mean - residual_mean,
                "residual_to_raw_cosine_ratio": residual_mean / max(raw_mean, 1e-8),
            },
        },
        "residual_probe_specificity": {
            "specificity_gap": _specificity_gap(artifact["feature_probe"]),
            **probe_stats,
        },
    }


def evaluate_artifacts(paths: list[Path]) -> dict:
    buckets: dict[str, dict[str, dict[str, list[float]]]] = {}
    raw_bucket: dict[str, list[float]] = {}

    for path in paths:
        artifact = _load(path)
        method = _method_name(path, artifact)
        partial = _evaluate_one(artifact)

        for metric, value in partial["scaled_qwen_layer_hierarchy"].items():
            buckets.setdefault("scaled_qwen_layer_hierarchy", {}).setdefault(method, {}).setdefault(metric, []).append(float(value))

        for metric, value in partial["residual_orthogonality"]["raw_hidden_states"].items():
            raw_bucket.setdefault(metric, []).append(float(value))
        for metric, value in partial["residual_orthogonality"]["candidate_method"].items():
            buckets.setdefault("residual_orthogonality", {}).setdefault(method, {}).setdefault(metric, []).append(float(value))

        for metric, value in partial["residual_probe_specificity"].items():
            buckets.setdefault("residual_probe_specificity", {}).setdefault(method, {}).setdefault(metric, []).append(float(value))

    scores = {"_slice": "test", "experiments": {}}
    for experiment, methods in buckets.items():
        scores["experiments"][experiment] = {"results": {}}
        for method, metrics in sorted(methods.items()):
            scores["experiments"][experiment]["results"][method] = {
                metric: float(sum(values) / len(values))
                for metric, values in sorted(metrics.items())
            }

    if raw_bucket:
        scores["experiments"].setdefault("residual_orthogonality", {"results": {}})
        scores["experiments"]["residual_orthogonality"]["results"]["raw_hidden_states"] = {
            metric: float(sum(values) / len(values))
            for metric, values in sorted(raw_bucket.items())
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        action="append",
        default=None,
        help="Path to a method artifact. May be provided multiple times.",
    )
    parser.add_argument(
        "--from-train-scores",
        default=None,
        help="Optional scores_train.json path; defaults to all methods on disk when omitted.",
    )
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    if args.artifact:
        artifact_paths = [Path(path) for path in args.artifact]
    elif args.from_train_scores:
        method_names = _method_names_from_train_scores(Path(args.from_train_scores))
        artifact_paths = _artifacts_for_methods(method_names)
    else:
        artifact_paths = _discover_artifacts()

    if not artifact_paths:
        raise FileNotFoundError(f"No artifacts found with {DEFAULT_ARTIFACT_GLOB}")
    for artifact_path in artifact_paths:
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing method artifact: {artifact_path}")

    scores = evaluate_artifacts(artifact_paths)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
