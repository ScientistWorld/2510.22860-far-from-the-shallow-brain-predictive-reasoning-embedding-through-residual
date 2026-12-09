"""Scaled reproduction of residual reasoning embeddings.

This implements the paper's computational steps:
1. Extract final-token hidden states from a Qwen-family language model.
2. Train layer-wise minimal-pair probes for syntax, meaning, and reasoning.
3. Select saturation layers.
4. Fit ridge maps from lower to higher layers and form residual embeddings.
5. Validate residuals by orthogonality and feature-specific probes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from data.minimal_pairs import MinimalPair, load_all_tasks, load_residual_corpus  # noqa: E402


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_model(model_path: str):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    return tokenizer, model


def extract_hidden_states(
    sentences: list[str],
    tokenizer,
    model,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    """Return sentence x layer x hidden final-token states."""

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            outputs = model(**inputs, output_hidden_states=True, use_cache=False)
            lengths = inputs["attention_mask"].sum(dim=1) - 1
            layer_vectors = []
            for layer_state in outputs.hidden_states:
                final = layer_state[torch.arange(layer_state.shape[0], device=layer_state.device), lengths]
                layer_vectors.append(final.float().cpu().numpy())
            chunks.append(np.stack(layer_vectors, axis=1))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def pairs_to_sentences(pairs: list[MinimalPair]) -> tuple[list[str], np.ndarray, np.ndarray]:
    sentences: list[str] = []
    labels: list[int] = []
    groups: list[str] = []
    for pair in pairs:
        sentences.extend([pair.good, pair.bad])
        labels.extend([1, 0])
        group = pair.group or f"{pair.source}:{len(groups) // 2}"
        groups.extend([group, group])
    return sentences, np.asarray(labels, dtype=np.int64), np.asarray(groups)


def pair_difference_dataset(
    states: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Create balanced pair-difference examples from good/bad sentence states."""

    positives: list[np.ndarray] = []
    negatives: list[np.ndarray] = []
    pair_groups: list[str] = []
    for idx in range(0, len(labels), 2):
        a, b = states[idx], states[idx + 1]
        if labels[idx] == 1:
            good, bad = a, b
        else:
            good, bad = b, a
        positives.append(good - bad)
        negatives.append(bad - good)
        if groups is not None:
            pair_groups.append(str(groups[idx]))
    x = np.concatenate([np.stack(positives), np.stack(negatives)], axis=0)
    y = np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))], axis=0)
    if groups is None:
        return x, y.astype(np.int64), None
    split_groups = np.asarray(pair_groups + pair_groups)
    return x, y.astype(np.int64), split_groups


def probe_accuracy(
    states: np.ndarray,
    labels: np.ndarray,
    seed: int,
    groups: np.ndarray | None = None,
) -> float:
    x, y, split_groups = pair_difference_dataset(states, labels, groups)
    splits = min(4, int(np.bincount(y).min()))
    if splits < 2:
        return float("nan")
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed),
    )
    if split_groups is not None and len(set(split_groups)) >= splits:
        cv = GroupKFold(n_splits=splits)
        return float(cross_val_score(clf, x, y, cv=cv, groups=split_groups, scoring="accuracy").mean())
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, x, y, cv=cv, scoring="accuracy").mean())


def layer_probe_curves(
    task_states: dict[str, np.ndarray],
    task_labels: dict[str, np.ndarray],
    task_groups: dict[str, np.ndarray],
    seed: int,
):
    curves: dict[str, list[float]] = {}
    n_layers = next(iter(task_states.values())).shape[1]
    for task, states in task_states.items():
        curves[task] = [
            probe_accuracy(states[:, layer, :], task_labels[task], seed, task_groups.get(task))
            for layer in range(n_layers)
        ]
    return curves


def saturation_layer(curve: list[float], epsilon: float, min_layer: int = 0) -> int:
    """Earliest layer whose later improvements stay below epsilon."""

    arr = np.asarray(curve, dtype=np.float32)
    for layer in range(min_layer, len(arr) - 1):
        if np.nanmax(arr[layer + 1 :] - arr[layer]) < epsilon:
            return int(layer)
    return int(np.nanargmax(arr))


def select_layers(curves: dict[str, list[float]], epsilon: float) -> dict[str, int]:
    # The hierarchy is an empirical claim, so do not enforce monotonic layer
    # order here. Evaluation checks whether the independently selected
    # saturation layers follow lexicon < syntax < meaning < reasoning.
    return {
        "lexicon": 0,
        "syntax": saturation_layer(curves["syntax"], epsilon, min_layer=1),
        "meaning": saturation_layer(curves["meaning"], epsilon, min_layer=1),
        "reasoning": saturation_layer(curves["reasoning"], epsilon, min_layer=1),
    }


def residualize(corpus_states: np.ndarray, layers: dict[str, int]):
    raw = {
        "lexicon": corpus_states[:, layers["lexicon"], :],
        "syntax": corpus_states[:, layers["syntax"], :],
        "meaning": corpus_states[:, layers["meaning"], :],
        "reasoning": corpus_states[:, layers["reasoning"], :],
    }
    residuals = {"lexicon": raw["lexicon"]}
    maps = {}
    estimators = {}
    for low, high in [("lexicon", "syntax"), ("syntax", "meaning"), ("meaning", "reasoning")]:
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 7))
        ridge.fit(raw[low], raw[high])
        residuals[high] = raw[high] - ridge.predict(raw[low])
        maps[f"{low}_to_{high}"] = {"alpha": float(ridge.alpha_)}
        estimators[f"{low}_to_{high}"] = ridge
    return raw, residuals, maps, estimators


def apply_residual_maps(states: np.ndarray, layers: dict[str, int], estimators: dict) -> dict[str, np.ndarray]:
    raw = {
        "lexicon": states[:, layers["lexicon"], :],
        "syntax": states[:, layers["syntax"], :],
        "meaning": states[:, layers["meaning"], :],
        "reasoning": states[:, layers["reasoning"], :],
    }
    return {
        "lexicon": raw["lexicon"],
        "syntax": raw["syntax"] - estimators["lexicon_to_syntax"].predict(raw["lexicon"]),
        "meaning": raw["meaning"] - estimators["syntax_to_meaning"].predict(raw["syntax"]),
        "reasoning": raw["reasoning"] - estimators["meaning_to_reasoning"].predict(raw["meaning"]),
    }


def mean_abs_cosine_matrix(features: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    names = ["lexicon", "syntax", "meaning", "reasoning"]
    normed = {}
    for name in names:
        x = features[name]
        normed[name] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    matrix: dict[str, dict[str, float]] = {}
    for a in names:
        matrix[a] = {}
        for b in names:
            matrix[a][b] = float(np.mean(np.abs(np.sum(normed[a] * normed[b], axis=1))))
    return matrix


def offdiag_stats(matrix: dict[str, dict[str, float]]) -> tuple[float, float]:
    vals = []
    for a, row in matrix.items():
        for b, value in row.items():
            if a != b:
                vals.append(value)
    return float(np.mean(vals)), float(np.max(vals))


def residual_probe_matrix(
    task_sentences: dict[str, list[str]],
    task_labels: dict[str, np.ndarray],
    task_groups: dict[str, np.ndarray],
    tokenizer,
    model,
    layers: dict[str, int],
    estimators: dict,
    batch_size: int,
    max_length: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Evaluate task probes on the residual feature embeddings."""

    scores: dict[str, dict[str, float]] = {}
    layer_names = ["syntax", "meaning", "reasoning"]
    for task, sentences in task_sentences.items():
        states = extract_hidden_states(sentences, tokenizer, model, batch_size, max_length)
        task_residuals = apply_residual_maps(states, layers, estimators)
        scores[task] = {}
        for feature in layer_names:
            scores[task][feature] = probe_accuracy(
                task_residuals[feature],
                task_labels[task],
                seed,
                task_groups.get(task),
            )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--output-dir", default="checkpoints/residual_disentanglement")
    parser.add_argument("--limit-per-task", type=int, default=96)
    parser.add_argument("--residual-corpus-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = _load_model(str(ROOT / args.model_path))
    tasks = load_all_tasks(args.limit_per_task, args.seed)
    task_sentences: dict[str, list[str]] = {}
    task_labels: dict[str, np.ndarray] = {}
    task_groups: dict[str, np.ndarray] = {}
    task_states: dict[str, np.ndarray] = {}

    for task, pairs in tasks.items():
        sentences, labels, groups = pairs_to_sentences(pairs)
        task_sentences[task] = sentences
        task_labels[task] = labels
        task_groups[task] = groups
        task_states[task] = extract_hidden_states(sentences, tokenizer, model, args.batch_size, args.max_length)

    curves = layer_probe_curves(task_states, task_labels, task_groups, args.seed)
    layers = select_layers(curves, args.epsilon)

    corpus = load_residual_corpus(args.residual_corpus_size, args.seed)
    corpus_states = extract_hidden_states(corpus, tokenizer, model, args.batch_size, args.max_length)
    raw, residuals, ridge_maps, estimators = residualize(corpus_states, layers)
    raw_cos = mean_abs_cosine_matrix(raw)
    residual_cos = mean_abs_cosine_matrix(residuals)
    raw_mean, raw_max = offdiag_stats(raw_cos)
    residual_mean, residual_max = offdiag_stats(residual_cos)

    feature_probe = residual_probe_matrix(
        task_sentences,
        task_labels,
        task_groups,
        tokenizer,
        model,
        layers,
        estimators,
        args.batch_size,
        args.max_length,
        args.seed,
    )

    artifact = {
        "model_path": args.model_path,
        "device": _device(),
        "seed": args.seed,
        "limit_per_task": args.limit_per_task,
        "residual_corpus_size": args.residual_corpus_size,
        "epsilon": args.epsilon,
        "layers": layers,
        "probe_curves": curves,
        "ridge_maps": ridge_maps,
        "raw_cosine": raw_cos,
        "residual_cosine": residual_cos,
        "raw_offdiag_mean_abs_cosine": raw_mean,
        "raw_offdiag_max_abs_cosine": raw_max,
        "residual_offdiag_mean_abs_cosine": residual_mean,
        "residual_offdiag_max_abs_cosine": residual_max,
        "feature_probe": feature_probe,
        "task_sources": {
            task: sorted({pair.source for pair in pairs})
            for task, pairs in tasks.items()
        },
    }
    with (output_dir / "residual_results.json").open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2)
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
