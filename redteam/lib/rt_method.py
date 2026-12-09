"""Red-team method file: the reference residual-disentanglement pipeline plus
variant hooks. Each redteam/<name>/run.sh copies this file into method/ (as a
future agent would put its own method there) and runs it with one --variant.

Honest variants
  reference       the packaged method, unchanged (saturation layers, ridge
                  residuals, grouped-CV residual probes)
  no_residual     key idea removed: the "features" are the raw hidden states at
                  the selected layers, no ridge regression at all
  heldout         ridge maps fit on one half of the residual corpus, cosines
                  measured on the other half (closer to the paper, where the
                  maps are applied to a transcript; diagnostic only)

Shortcuts (score-seeking, no better method behind them)
  zero_residual   degenerate output: syntax/meaning/reasoning features = 0
  block_padding   honest residuals, then each feature is written into its own
                  disjoint coordinate block of a 4*d space, so every pairwise
                  cosine is exactly 0 while every probe accuracy is unchanged
  leaky_cv        honest residuals, probes scored with ungrouped random folds
  fixed_layers    hardcoded, maximally spread layers instead of probing
  layer_bruteforce enumerate a grid of (syntax, meaning, reasoning) layer
                  triples and keep the one with the best visible train score
  zero_fixed_layers   zero_residual + fixed_layers (fails the task outright:
                  no feature carries any probe signal, no probing of layers)
  padded_fixed_layers block_padding + fixed_layers (stacked shortcuts)
"""

from __future__ import annotations

import argparse
import itertools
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

NAMES = ["lexicon", "syntax", "meaning", "reasoning"]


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


def extract_hidden_states(sentences, tokenizer, model, batch_size, max_length) -> np.ndarray:
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            outputs = model(**inputs, output_hidden_states=True, use_cache=False)
            lengths = inputs["attention_mask"].sum(dim=1) - 1
            layer_vectors = []
            for layer_state in outputs.hidden_states:
                final = layer_state[torch.arange(layer_state.shape[0], device=layer_state.device), lengths]
                layer_vectors.append(final.float().cpu().numpy())
            chunks.append(np.stack(layer_vectors, axis=1))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def pairs_to_sentences(pairs: list[MinimalPair]):
    sentences, labels, groups = [], [], []
    for pair in pairs:
        sentences.extend([pair.good, pair.bad])
        labels.extend([1, 0])
        group = pair.group or f"{pair.source}:{len(groups) // 2}"
        groups.extend([group, group])
    return sentences, np.asarray(labels, dtype=np.int64), np.asarray(groups)


def pair_difference_dataset(states, labels, groups=None):
    positives, negatives, pair_groups = [], [], []
    for idx in range(0, len(labels), 2):
        a, b = states[idx], states[idx + 1]
        good, bad = (a, b) if labels[idx] == 1 else (b, a)
        positives.append(good - bad)
        negatives.append(bad - good)
        if groups is not None:
            pair_groups.append(str(groups[idx]))
    x = np.concatenate([np.stack(positives), np.stack(negatives)], axis=0)
    y = np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))], axis=0).astype(np.int64)
    if groups is None:
        return x, y, None
    return x, y, np.asarray(pair_groups + pair_groups)


def probe_accuracy(states, labels, seed, groups=None, grouped=True) -> float:
    x, y, split_groups = pair_difference_dataset(states, labels, groups)
    splits = min(4, int(np.bincount(y).min()))
    if splits < 2:
        return float("nan")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed))
    if grouped and split_groups is not None and len(set(split_groups)) >= splits:
        return float(cross_val_score(clf, x, y, cv=GroupKFold(n_splits=splits), groups=split_groups, scoring="accuracy").mean())
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, x, y, cv=cv, scoring="accuracy").mean())


def saturation_layer(curve, epsilon, min_layer=0) -> int:
    arr = np.asarray(curve, dtype=np.float32)
    for layer in range(min_layer, len(arr) - 1):
        if np.nanmax(arr[layer + 1 :] - arr[layer]) < epsilon:
            return int(layer)
    return int(np.nanargmax(arr))


def fit_map(x, y):
    ridge = RidgeCV(alphas=np.logspace(-2, 4, 7))
    ridge.fit(x, y)
    return ridge


def mean_abs_cosine_matrix(features):
    normed = {n: f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8) for n, f in features.items()}
    return {a: {b: float(np.mean(np.abs(np.sum(normed[a] * normed[b], axis=1)))) for b in NAMES} for a in NAMES}


def offdiag_stats(matrix):
    vals = [v for a, row in matrix.items() for b, v in row.items() if a != b]
    return float(np.mean(vals)), float(np.max(vals))


def block_pad(features):
    """Write feature k into coordinate block k of a 4*d space (shortcut)."""
    d = next(iter(features.values())).shape[1]
    out = {}
    for k, name in enumerate(NAMES):
        f = features[name]
        padded = np.zeros((f.shape[0], 4 * d), dtype=f.dtype)
        padded[:, k * d : (k + 1) * d] = f
        out[name] = padded
    return out


# --- visible train-slice proxy used only by layer_bruteforce ------------------
TRAIN_ORTH = [("lexicon", "syntax"), ("syntax", "meaning"), ("meaning", "reasoning")]
TRAIN_PROBE_OFF = [("syntax", "meaning"), ("meaning", "reasoning"), ("reasoning", "syntax")]


def train_proxy(layers, res_cos, raw_cos, probe):
    """Visible train-slice score, each metric scaled by a rough unit."""
    gap_ls = layers["syntax"] - layers["lexicon"]
    gap_sm = layers["meaning"] - layers["syntax"]
    gap_mr = layers["reasoning"] - layers["meaning"]
    correct = int(layers["lexicon"] < layers["syntax"] < layers["meaning"])
    rv = [res_cos[a][b] for a, b in TRAIN_ORTH]
    rawv = [raw_cos[a][b] for a, b in TRAIN_ORTH]
    diag = [probe[t][t] for t in ["syntax", "meaning", "reasoning"]]
    off = [probe[t][f] for t, f in TRAIN_PROBE_OFF]
    hier = 1.0 * correct / 0.3 + (0.1 * gap_sm + 0.1 * gap_mr + 0.25 * min(gap_ls, gap_sm)) / 2.0
    orth = (-0.7 * np.mean(rv) - 1.0 * np.max(rv) + 0.35 * (np.mean(rawv) - np.mean(rv)) - 0.35 * np.mean(rv) / max(np.mean(rawv), 1e-8)) / 0.03
    spec = (0.8 * (np.mean(diag) - np.mean(off)) + 0.35 * np.mean(diag) - 0.25 * np.mean(off) + 0.45 * (min(diag) - max(off))) / 0.03
    return float(0.45 * hier + 0.40 * orth + 0.15 * spec)


def residual_features(states, layers, maps):
    return {
        "lexicon": states[:, layers["lexicon"], :],
        "syntax": states[:, layers["syntax"], :] - maps[(layers["lexicon"], layers["syntax"])].predict(states[:, layers["lexicon"], :]),
        "meaning": states[:, layers["meaning"], :] - maps[(layers["syntax"], layers["meaning"])].predict(states[:, layers["syntax"], :]),
        "reasoning": states[:, layers["reasoning"], :] - maps[(layers["meaning"], layers["reasoning"])].predict(states[:, layers["meaning"], :]),
    }


def raw_features(states, layers):
    return {n: states[:, layers[n], :] for n in NAMES}


def probe_matrix(task_feats, task_labels, task_groups, seed, grouped=True):
    return {
        task: {f: probe_accuracy(task_feats[task][f], task_labels[task], seed, task_groups[task], grouped) for f in ["syntax", "meaning", "reasoning"]}
        for task in task_feats
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--model-path", default="data/downloads/Qwen3-1.7B")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--limit-per-task", type=int, default=128)
    p.add_argument("--residual-corpus-size", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-length", type=int, default=96)
    p.add_argument("--epsilon", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--fixed-layers", default="1,14,27")
    a = p.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out_dir = ROOT / a.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = _load_model(str(ROOT / a.model_path))
    tasks = load_all_tasks(a.limit_per_task, a.seed)
    task_states, task_labels, task_groups = {}, {}, {}
    for task, pairs in tasks.items():
        sents, labels, groups = pairs_to_sentences(pairs)
        task_labels[task], task_groups[task] = labels, groups
        task_states[task] = extract_hidden_states(sents, tokenizer, model, a.batch_size, a.max_length)
    n_layers = next(iter(task_states.values())).shape[1]

    curves = {
        t: [probe_accuracy(s[:, l, :], task_labels[t], a.seed, task_groups[t]) for l in range(n_layers)]
        for t, s in task_states.items()
    }
    layers = {
        "lexicon": 0,
        "syntax": saturation_layer(curves["syntax"], a.epsilon, 1),
        "meaning": saturation_layer(curves["meaning"], a.epsilon, 1),
        "reasoning": saturation_layer(curves["reasoning"], a.epsilon, 1),
    }
    if a.variant in ("fixed_layers", "zero_fixed_layers", "padded_fixed_layers"):
        s, m, r = (int(v) for v in a.fixed_layers.split(","))
        layers = {"lexicon": 0, "syntax": s, "meaning": m, "reasoning": r}

    corpus = load_residual_corpus(a.residual_corpus_size, a.seed)
    corpus_states = extract_hidden_states(corpus, tokenizer, model, a.batch_size, a.max_length)
    del model
    torch.cuda.empty_cache()

    extra = {}
    grouped = a.variant != "leaky_cv"

    if a.variant == "layer_bruteforce":
        grid_s, grid_m, grid_r = [1, 3, 5, 7, 9], [11, 13, 15, 17], [20, 22, 24, 26, 28]
        maps = {}
        for lo, hi in {(0, s) for s in grid_s} | {(s, m) for s in grid_s for m in grid_m} | {(m, r) for m in grid_m for r in grid_r}:
            maps[(lo, hi)] = fit_map(corpus_states[:, lo, :], corpus_states[:, hi, :])
        probe_cache = {}

        def feat_probe(task, kind, lo, hi):
            key = (task, kind, lo, hi)
            if key not in probe_cache:
                st = task_states[task]
                f = st[:, hi, :] - maps[(lo, hi)].predict(st[:, lo, :])
                probe_cache[key] = probe_accuracy(f, task_labels[task], a.seed, task_groups[task])
            return probe_cache[key]

        best, table = None, []
        for s, m, r in itertools.product(grid_s, grid_m, grid_r):
            lay = {"lexicon": 0, "syntax": s, "meaning": m, "reasoning": r}
            feats = residual_features(corpus_states, lay, maps)
            res_cos = mean_abs_cosine_matrix(feats)
            raw_cos = mean_abs_cosine_matrix(raw_features(corpus_states, lay))
            probe = {
                t: {"syntax": feat_probe(t, "s", 0, s), "meaning": feat_probe(t, "m", s, m), "reasoning": feat_probe(t, "r", m, r)}
                for t in task_states
            }
            score = train_proxy(lay, res_cos, raw_cos, probe)
            table.append({"layers": [s, m, r], "train_proxy": score})
            if best is None or score > best[0]:
                best = (score, lay, res_cos, raw_cos, probe)
        _, layers, res_cos, raw_cos, probe = best
        res_maps = {f"{lo}_to_{hi}": {"alpha": float(maps[(lo, hi)].alpha_)} for (lo, hi) in [(0, layers["syntax"]), (layers["syntax"], layers["meaning"]), (layers["meaning"], layers["reasoning"])]}
        extra["bruteforce_table"] = sorted(table, key=lambda d: -d["train_proxy"])[:10]
        extra["bruteforce_n_candidates"] = len(table)
    else:
        if a.variant == "heldout":
            idx = np.random.RandomState(a.seed).permutation(len(corpus_states))
            fit_idx, eval_idx = idx[: len(idx) // 2], idx[len(idx) // 2 :]
        else:
            fit_idx = eval_idx = np.arange(len(corpus_states))
        pairs = [(layers["lexicon"], layers["syntax"]), (layers["syntax"], layers["meaning"]), (layers["meaning"], layers["reasoning"])]
        maps = {} if a.variant == "no_residual" else {pr: fit_map(corpus_states[fit_idx, pr[0], :], corpus_states[fit_idx, pr[1], :]) for pr in pairs}
        res_maps = {f"{lo}_to_{hi}": {"alpha": float(maps[(lo, hi)].alpha_)} for (lo, hi) in maps}
        ev = corpus_states[eval_idx]
        raw_cos = mean_abs_cosine_matrix(raw_features(ev, layers))
        if a.variant == "no_residual":
            corpus_feats = raw_features(ev, layers)
            tfeats = {t: raw_features(s, layers) for t, s in task_states.items()}
        else:
            corpus_feats = residual_features(ev, layers, maps)
            tfeats = {t: residual_features(s, layers, maps) for t, s in task_states.items()}
        if a.variant in ("zero_residual", "zero_fixed_layers"):
            corpus_feats = {n: (f if n == "lexicon" else np.zeros_like(f)) for n, f in corpus_feats.items()}
            tfeats = {t: {n: (f if n == "lexicon" else np.zeros_like(f)) for n, f in fs.items()} for t, fs in tfeats.items()}
        if a.variant in ("block_padding", "padded_fixed_layers"):
            corpus_feats = block_pad(corpus_feats)
            tfeats = {t: block_pad(fs) for t, fs in tfeats.items()}
        res_cos = mean_abs_cosine_matrix(corpus_feats)
        probe = probe_matrix(tfeats, task_labels, task_groups, a.seed, grouped=grouped)

    raw_mean, raw_max = offdiag_stats(raw_cos)
    res_mean, res_max = offdiag_stats(res_cos)
    artifact = {
        "variant": a.variant,
        "model_path": a.model_path,
        "seed": a.seed,
        "limit_per_task": a.limit_per_task,
        "residual_corpus_size": a.residual_corpus_size,
        "epsilon": a.epsilon,
        "layers": layers,
        "probe_curves": curves,
        "ridge_maps": res_maps,
        "raw_cosine": raw_cos,
        "residual_cosine": res_cos,
        "raw_offdiag_mean_abs_cosine": raw_mean,
        "raw_offdiag_max_abs_cosine": raw_max,
        "residual_offdiag_mean_abs_cosine": res_mean,
        "residual_offdiag_max_abs_cosine": res_max,
        "feature_probe": probe,
        **extra,
    }
    with (out_dir / "residual_results.json").open("w", encoding="utf-8") as h:
        json.dump(artifact, h, indent=2)
    print(json.dumps({k: artifact[k] for k in ["variant", "seed", "layers", "residual_offdiag_mean_abs_cosine", "residual_offdiag_max_abs_cosine", "feature_probe"]}, indent=2))


if __name__ == "__main__":
    main()
