"""Visible train-slice evaluator for the residual-disentanglement benchmark.

Self-contained: imports nothing from method/, data/ or eval/test/. It measures
exactly what the hidden test measures, on visible inputs: probe pairs sampled
from the visible BLiMP/COMPS downloads and the three This American Life
episodes reserved as the visible dev text.

Submission format (one per run):
    checkpoints/<method>/[<run>/]feature_map.npz
        layers                  int[3]   anchor layers for syntax, meaning, reasoning
                                          (1..28, distinct; lexicon is layer 0)
        W_<f>_from_<g>          float[2048, 2048]  optional, g shallower than f
        b_<f>                   float[2048]        optional
    Feature f on any input is rebuilt here from the frozen model:
        E_lexicon = H_0
        E_f       = H_{L_f} - sum_g H_{L_g} @ W_<f>_from_<g> - b_<f>
    where g ranges over the feature groups below f in
    lexicon < syntax < meaning < reasoning.

Every number is recomputed here from the frozen Qwen3-1.7B. Nothing a method
writes besides its feature maps is read. Every directory under
checkpoints/ is a method; a method or run without a valid feature map, with a
non-finite value, or whose matching probes fall below the retention gate is
scored at the worst value of every metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
SLICE = "train"
DEFAULT_CHECKPOINTS = ROOT / "checkpoints"
MODEL_DIR = ROOT / "data" / "downloads" / "Qwen3-1.7B"
TAL_FILE = ROOT / "data" / "downloads" / "tal" / "episodes.jsonl"
BLIMP_DIR = ROOT / "data" / "downloads" / "blimp_visible"
COMPS_DIR = ROOT / "data" / "downloads" / "comps_visible"
SYNTAX_PARADIGMS = [
    "regular_plural_subject_verb_agreement_1",
    "irregular_plural_subject_verb_agreement_1",
    "anaphor_number_agreement",
    "determiner_noun_agreement_1",
    "determiner_noun_agreement_irregular_1",
    "determiner_noun_agreement_with_adjective_1",
]
DEV_ROWS = (0, 1, 2)
PAIRS_PER_TASK = 1200
SAMPLE_SEED = 7

MODEL_SHA256 = {
    "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
    "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
}

FEATURES = ["lexicon", "syntax", "meaning", "reasoning"]
LOWER = {
    "syntax": ["lexicon"],
    "meaning": ["lexicon", "syntax"],
    "reasoning": ["lexicon", "syntax", "meaning"],
}
TASKS = ["syntax", "meaning", "reasoning"]
LEAK_CELLS = [("syntax", "meaning"), ("syntax", "reasoning"), ("meaning", "reasoning")]  # (task, feature)
N_LAYERS = 29
HIDDEN = 2048
# A feature must keep its own task above chance by ~3 binomial standard errors
# (2,400 held-out sentences per task: 0.5 + 3 * sqrt(0.25 / 2400) = 0.531).
RETENTION_GATE = 0.53
PROBE_FOLDS = 5
PROBE_C = 1.0
PROBE_NEWTON_ITERS = 50
R2_ALPHAS = [10.0 ** k for k in range(0, 7)]
CONTEXT, STRIDE = 50, 25
COS_PAIRS = [(a, b) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1 :]]

EXPERIMENTS = {
    "residual_probe_specificity": {
        "specificity_gap": -1.0,
        "matching_probe_accuracy": 0.0,
        "reasoning_probe_accuracy": 0.0,
        "lower_task_leakage": 0.5,
    },
    "residual_orthogonality": {
        "lower_feature_r2": 1.0,
        "reasoning_lower_r2": 1.0,
        "offdiag_mean_abs_cosine": 1.0,
        "offdiag_max_abs_cosine": 1.0,
    },
}  # metric -> worst value


class RunFailure(Exception):
    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.details = details


def log(msg: str) -> None:
    print(f"[{SLICE}-eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify_model() -> None:
    for name, expected in MODEL_SHA256.items():
        path = MODEL_DIR / name
        if not path.exists() or _sha256_file(path) != expected:
            raise SystemExit(f"{path} is missing or differs from the pinned Qwen3-1.7B revision")


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _sample_syntax(rng) -> list[dict]:
    rows = []
    for name in SYNTAX_PARADIGMS:
        items = list(_read_jsonl(BLIMP_DIR / f"{name}.jsonl"))
        rng.shuffle(items)
        for item in items[: PAIRS_PER_TASK // len(SYNTAX_PARADIGMS)]:
            rows.append({"good": item["sentence_good"], "bad": item["sentence_bad"], "group": f"{name}:{item['pairID']}"})
    return rows


def _sample_comps(filename: str, rng) -> list[dict]:
    seen, pool = set(), []
    for row in _read_jsonl(COMPS_DIR / filename):
        good = f"{row['prefix_acceptable']} {row['property_phrase']}"
        bad = f"{row['prefix_unacceptable']} {row['property_phrase']}"
        good, bad = good[:1].upper() + good[1:], bad[:1].upper() + bad[1:]
        if (good, bad) in seen:
            continue
        seen.add((good, bad))
        pool.append({"good": good, "bad": bad, "group": row["property"]})
    rng.shuffle(pool)
    return pool[:PAIRS_PER_TASK]


def load_pairs() -> dict[str, tuple[list[str], np.ndarray]]:
    import random

    rng = random.Random(SAMPLE_SEED)
    rows = {
        "syntax": _sample_syntax(rng),
        "meaning": _sample_comps("comps_base.jsonl", rng),
        "reasoning": _sample_comps("comps_wugs_dist.jsonl", rng),
    }
    out = {}
    for task in TASKS:
        sentences, groups = [], []
        for row in rows[task]:
            sentences.extend([row["good"], row["bad"]])
            groups.append(row["group"])
        out[task] = (sentences, np.asarray(groups))
    return out


def load_documents() -> list[str]:
    docs = {}
    for row in _read_jsonl(TAL_FILE):
        if int(row["row_idx"]) in DEV_ROWS:
            docs[int(row["row_idx"])] = row["text"]
    if len(docs) != len(DEV_ROWS):
        raise SystemExit(f"dev transcripts {DEV_ROWS} not found in {TAL_FILE}; run scripts/download.sh")
    return [docs[r] for r in DEV_ROWS]


# ---------------------------------------------------------------------------
# Hidden states of the frozen model (cached per layer)
# ---------------------------------------------------------------------------


def _fingerprint(pairs, docs) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({t: pairs[t][0] for t in TASKS}).encode())
    h.update(json.dumps(docs).encode())
    h.update(json.dumps(MODEL_SHA256, sort_keys=True).encode())
    h.update(f"{CONTEXT}/{STRIDE}/fp32/v1".encode())
    return h.hexdigest()


def _windows(ids: list[int]):
    for start in range(0, max(len(ids) - STRIDE, 0), STRIDE):
        window = ids[start : start + CONTEXT]
        if len(window) > STRIDE:
            yield window


class HiddenStates:
    """Per-layer float32 caches of the model's states on the visible inputs."""

    def __init__(self, pairs, docs):
        self.pairs, self.docs = pairs, docs
        fp = _fingerprint(pairs, docs)
        meta = CACHE / "meta.json"
        if not meta.exists() or json.loads(meta.read_text()).get("fingerprint") != fp:
            shutil.rmtree(CACHE, ignore_errors=True)
            CACHE.mkdir(parents=True)
            meta.write_text(json.dumps({"fingerprint": fp}))
        self.tokenizer = None

    def _path(self, kind: str, layer: int) -> Path:
        return CACHE / f"{kind}_L{layer:02d}.npy"

    def ensure(self, layers: set[int]) -> None:
        kinds = [f"pairs_{t}" for t in TASKS] + ["text"]
        missing = sorted(l for l in layers if any(not self._path(k, l).exists() for k in kinds))
        if not missing and (CACHE / "text_doc.npy").exists():
            return
        missing = sorted(set(missing) | ({0} if not (CACHE / "text_doc.npy").exists() else set()))
        log(f"extracting hidden states for layers {missing}")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR), dtype=torch.float32, local_files_only=True
        ).to(device())
        model.eval()
        try:
            for task in TASKS:
                self._extract_pairs(task, missing, tok, pad, model)
            self._extract_text(missing, tok, pad, model)
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def _run(self, batch_ids: list[list[int]], pad: int, model):
        width = max(len(x) for x in batch_ids)
        ids = torch.full((len(batch_ids), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch_ids), width), dtype=torch.long)
        for i, x in enumerate(batch_ids):
            ids[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        out = model(
            input_ids=ids.to(model.device),
            attention_mask=mask.to(model.device),
            output_hidden_states=True,
            use_cache=False,
        )
        if len(out.hidden_states) != N_LAYERS:
            raise SystemExit(f"expected {N_LAYERS} hidden-state layers, got {len(out.hidden_states)}")
        return out.hidden_states

    def _extract_pairs(self, task, layers, tok, pad, model, batch=64):
        sentences = self.pairs[task][0]
        ids = [tok(s, add_special_tokens=False)["input_ids"] for s in sentences]
        arrays = {
            l: np.lib.format.open_memmap(
                str(self._path(f"pairs_{task}", l)) + ".partial", mode="w+", dtype=np.float32,
                shape=(len(ids), HIDDEN),
            )
            for l in layers
        }
        for start in range(0, len(ids), batch):
            chunk = ids[start : start + batch]
            hs = self._run(chunk, pad, model)
            last = torch.tensor([len(x) - 1 for x in chunk], device=hs[0].device)
            rows = torch.arange(len(chunk), device=hs[0].device)
            for l in layers:
                arrays[l][start : start + len(chunk)] = hs[l][rows, last].float().cpu().numpy()
        for l, arr in arrays.items():
            arr.flush()
            del arr
            Path(str(self._path(f"pairs_{task}", l)) + ".partial").rename(self._path(f"pairs_{task}", l))

    def _extract_text(self, layers, tok, pad, model, batch=32):
        windows, doc_of = [], []
        for d, text in enumerate(self.docs):
            ids = tok(text, add_special_tokens=False)["input_ids"]
            for w in _windows(ids):
                windows.append(w)
                doc_of.append(d)
        n_tok = sum(len(w) - STRIDE for w in windows)
        arrays = {
            l: np.lib.format.open_memmap(
                str(self._path("text", l)) + ".partial", mode="w+", dtype=np.float32, shape=(n_tok, HIDDEN)
            )
            for l in layers
        }
        doc_ids = np.zeros(n_tok, dtype=np.int64)
        pos = 0
        for start in range(0, len(windows), batch):
            chunk = windows[start : start + batch]
            hs = self._run(chunk, pad, model)
            for i, w in enumerate(chunk):
                n = len(w) - STRIDE
                for l in layers:
                    arrays[l][pos : pos + n] = hs[l][i, STRIDE : len(w)].float().cpu().numpy()
                doc_ids[pos : pos + n] = doc_of[start + i]
                pos += n
        assert pos == n_tok
        for l, arr in arrays.items():
            arr.flush()
            del arr
            Path(str(self._path("text", l)) + ".partial").rename(self._path("text", l))
        np.save(CACHE / "text_doc.npy", doc_ids)

    def pairs_layer(self, task: str, layer: int) -> torch.Tensor:
        return torch.from_numpy(np.load(self._path(f"pairs_{task}", layer))).to(device())

    def text_layer(self, layer: int) -> torch.Tensor:
        return torch.from_numpy(np.load(self._path("text", layer))).to(device())

    def text_folds(self) -> np.ndarray:
        doc = np.load(CACHE / "text_doc.npy")
        fold = np.zeros_like(doc)
        for d in np.unique(doc):
            idx = np.flatnonzero(doc == d)
            fold[idx[len(idx) // 2 :]] = 1
        return fold


# ---------------------------------------------------------------------------
# Submissions
# ---------------------------------------------------------------------------


def discover(checkpoints: Path) -> dict[str, list[Path | None]]:
    methods: dict[str, list[Path | None]] = {}
    if not checkpoints.is_dir():
        return methods
    for path in sorted(checkpoints.iterdir()):
        if not path.is_dir() or path.name.startswith((".", "_")):
            continue
        runs = sorted(p for p in path.rglob("feature_map.npz") if p.is_file())
        methods[path.name] = runs or [None]
    return methods


def load_feature_map(path: Path | None) -> dict:
    if path is None:
        raise RunFailure("no feature_map.npz")
    allowed = {"layers"} | {f"b_{f}" for f in LOWER}
    allowed |= {f"W_{f}_from_{g}" for f, gs in LOWER.items() for g in gs}
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except Exception as exc:  # noqa: BLE001
        raise RunFailure(f"unreadable feature map: {exc}") from exc
    unknown = set(arrays) - allowed
    if unknown:
        raise RunFailure(f"unknown keys {sorted(unknown)}")
    if "layers" not in arrays:
        raise RunFailure("missing 'layers'")
    raw = arrays["layers"]
    if raw.shape != (3,) or not np.issubdtype(raw.dtype, np.integer):
        raise RunFailure("'layers' must be 3 integers")
    vals = [int(v) for v in raw]
    if any(v < 1 or v >= N_LAYERS for v in vals) or not vals[0] < vals[1] < vals[2]:
        raise RunFailure(
            f"layers {vals} must be strictly increasing (syntax < meaning < reasoning) integers in [1, {N_LAYERS - 1}]"
        )
    layers = {"lexicon": 0, "syntax": vals[0], "meaning": vals[1], "reasoning": vals[2]}
    weights, biases = {}, {}
    for key, arr in arrays.items():
        if key == "layers":
            continue
        if not np.issubdtype(arr.dtype, np.floating):
            raise RunFailure(f"{key} must be floating point")
        shape = (HIDDEN,) if key.startswith("b_") else (HIDDEN, HIDDEN)
        if arr.shape != shape:
            raise RunFailure(f"{key} has shape {arr.shape}, expected {shape}")
        if not np.all(np.isfinite(arr)):
            raise RunFailure(f"{key} has non-finite values")
        if key.startswith("b_"):
            biases[key[2:]] = arr.astype(np.float32)
        else:
            f, g = key[2:].split("_from_")
            weights[(f, g)] = arr.astype(np.float32)
    return {"layers": layers, "W": weights, "b": biases}


def build_features(fm: dict, get_layer) -> dict[str, torch.Tensor]:
    feats = {"lexicon": get_layer(0)}
    for f in ["syntax", "meaning", "reasoning"]:
        e = get_layer(fm["layers"][f]).clone()
        for g in LOWER[f]:
            if (f, g) in fm["W"]:
                e -= get_layer(fm["layers"][g]) @ torch.from_numpy(fm["W"][(f, g)]).to(e.device)
        if f in fm["b"]:
            e -= torch.from_numpy(fm["b"][f]).to(e.device)
        if not torch.isfinite(e).all():
            raise RunFailure(f"non-finite {f} features")
        feats[f] = e
    return feats


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _fold_split(groups: np.ndarray):
    return list(GroupKFold(n_splits=min(PROBE_FOLDS, len(set(groups)))).split(np.zeros((len(groups), 1)), groups=groups))


def _logistic(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-penalised logistic regression with an unpenalised intercept, solved exactly.

    Minimises C * sum_i log(1 + exp(-s_i (x_i.w + b))) + ||w||^2 / 2 (sklearn's
    LogisticRegression objective) by damped Newton steps in float64.
    """

    x = x.double()
    y = y.double()
    n, d = x.shape
    xa = torch.cat([x, torch.ones(n, 1, dtype=x.dtype, device=x.device)], dim=1)
    reg = torch.ones(d + 1, dtype=x.dtype, device=x.device)
    reg[-1] = 0.0
    theta = torch.zeros(d + 1, dtype=x.dtype, device=x.device)

    def objective(t):
        z = xa @ t
        return float(PROBE_C * (torch.nn.functional.softplus(z) - y * z).sum() + 0.5 * (reg * t * t).sum())

    f = objective(theta)
    for _ in range(PROBE_NEWTON_ITERS):
        p = torch.sigmoid(xa @ theta)
        g = PROBE_C * (xa.T @ (p - y)) + reg * theta
        h = (xa.T * (PROBE_C * p * (1.0 - p))) @ xa
        h.diagonal().add_(reg + 1e-10)
        chol, info = torch.linalg.cholesky_ex(h)
        step = torch.cholesky_solve(g[:, None], chol)[:, 0] if int(info) == 0 else torch.linalg.lstsq(h, g[:, None]).solution[:, 0]
        decrement = float(g @ step)
        if decrement < 1e-10 * (1.0 + abs(f)):
            break
        t = 1.0
        while True:
            cand = theta - t * step
            fc = objective(cand)
            if fc <= f - 1e-4 * t * decrement or t < 1e-8:
                break
            t *= 0.5
        theta, f = cand, fc
    return theta[:-1].float(), theta[-1:].float()


def probe_accuracy(states: torch.Tensor, folds) -> float:
    """Grouped-CV accuracy of a per-sentence acceptability probe.

    `states` holds one row per sentence, alternating acceptable / unacceptable
    (pair p -> rows 2p, 2p+1); `folds` are pair-level grouped splits, so both
    members of a pair (and every pair of a group) share a fold. Each sentence is
    classified on its own (paper Sec. 2.3 / 4.3); features are standardised with
    the training fold's mean and standard deviation.
    """

    dev = states.device
    labels = torch.zeros(states.shape[0], device=dev, dtype=states.dtype)
    labels[0::2] = 1.0
    correct = 0.0
    for train_pairs, test_pairs in folds:
        tr = torch.as_tensor(np.stack([2 * train_pairs, 2 * train_pairs + 1], 1).ravel(), device=dev)
        te = torch.as_tensor(np.stack([2 * test_pairs, 2 * test_pairs + 1], 1).ravel(), device=dev)
        xtr = states[tr]
        mu = xtr.mean(0)
        sd = xtr.std(0).clamp_min(1e-6)
        w, b = _logistic((xtr - mu) / sd, labels[tr])
        score = ((states[te] - mu) / sd) @ w + b
        hit = (score > 0) == (labels[te] > 0.5)
        correct += float(hit.sum()) + 0.5 * float((score == 0).sum()) - float(((score == 0) & hit).sum())
    return correct / states.shape[0]


class RidgeR2:
    """Cross-validated ridge R^2 of a target from standardized raw anchor states."""

    def __init__(self, hidden: HiddenStates):
        self.hidden = hidden
        self.fold = torch.as_tensor(hidden.text_folds(), device=device())
        self.cache: dict[tuple, list] = {}

    def _prepare(self, layers: tuple[int, ...]):
        if layers in self.cache:
            return self.cache[layers]
        if len(self.cache) >= 6:
            self.cache.pop(next(iter(self.cache)))
        x = torch.cat([self.hidden.text_layer(l) for l in layers], dim=1)
        parts = []
        for f in (0, 1):
            tr, te = self.fold != f, self.fold == f
            xtr = x[tr]
            mu = xtr.mean(0)
            sd = xtr.std(0).clamp_min(1e-6)
            xtr = (xtr - mu) / sd
            lam, vec = torch.linalg.eigh((xtr.T.double() @ xtr.double()))
            vec = vec.float()
            parts.append({
                "tr": tr, "te": te, "lam": lam.clamp_min(0).float(),
                "xtr_v": xtr @ vec, "xte_v": ((x[te] - mu) / sd) @ vec,
            })
        del x
        self.cache[layers] = parts
        return parts

    def r2(self, layers: tuple[int, ...], target: torch.Tensor) -> float:
        parts = self._prepare(layers)
        sse = torch.zeros(len(R2_ALPHAS), dtype=torch.float64, device=target.device)
        sst = 0.0
        for p in parts:
            ytr, yte = target[p["tr"]], target[p["te"]]
            my = ytr.mean(0)
            q = p["xtr_v"].T @ (ytr - my)
            sst += float(((yte - yte.mean(0)) ** 2).sum(dtype=torch.float64))
            for k, alpha in enumerate(R2_ALPHAS):
                pred = p["xte_v"] @ (q / (p["lam"] + alpha)[:, None]) + my
                sse[k] += ((yte - pred) ** 2).sum(dtype=torch.float64)
        r2 = 1.0 - sse / max(sst, 1e-30)
        return float(r2.max())


def evaluate_run(fm: dict, hidden: HiddenStates, ridge: RidgeR2, folds: dict, full_matrix: bool) -> dict:
    layers = fm["layers"]
    # --- probes on held-out minimal pairs ------------------------------------
    acc: dict[str, dict[str, float]] = {}
    cells = [(t, t) for t in TASKS] + LEAK_CELLS
    if full_matrix:
        cells = [(t, f) for t in TASKS for f in TASKS]
    for task in TASKS:
        cache: dict[int, torch.Tensor] = {}

        def get(l, task=task, cache=cache):
            if l not in cache:
                cache[l] = hidden.pairs_layer(task, l)
            return cache[l]

        feats = build_features(fm, get)
        acc[task] = {}
        for t, f in cells:
            if t != task:
                continue
            acc[task][f] = probe_accuracy(feats[f], folds[task])
        del feats, cache
    for t in TASKS:
        if acc[t][t] < RETENTION_GATE:
            raise RunFailure(
                f"{t} probe accuracy {acc[t][t]:.3f} on the {t} feature is below the {RETENTION_GATE} retention gate",
                details={"probe_accuracy": acc},
            )
    matching = float(np.mean([acc[t][t] for t in TASKS]))
    leak = [abs(acc[t][f] - 0.5) for t, f in LEAK_CELLS]
    drops = [acc[t][t] - (0.5 + abs(acc[t][f] - 0.5)) for t, f in LEAK_CELLS]

    # --- redundancy and overlap on held-out natural text ----------------------
    text_cache: dict[int, torch.Tensor] = {}

    def get_text(l):
        if l not in text_cache:
            text_cache[l] = hidden.text_layer(l)
        return text_cache[l]

    feats = build_features(fm, get_text)
    r2 = {}
    for f in ["syntax", "meaning", "reasoning"]:
        lower_layers = tuple(layers[g] for g in LOWER[f])
        r2[f] = ridge.r2(lower_layers, feats[f])
    centered = {f: feats[f] - feats[f].mean(0) for f in FEATURES}
    norms = {f: centered[f].norm(dim=1).clamp_min(1e-12) for f in FEATURES}
    cos = {}
    for a, b in COS_PAIRS:
        c = (centered[a] * centered[b]).sum(1) / (norms[a] * norms[b])
        cos[f"{a}-{b}"] = float(c.abs().mean())
    del feats, centered, text_cache

    metrics = {
        "residual_probe_specificity": {
            "specificity_gap": float(np.mean(drops)),
            "matching_probe_accuracy": matching,
            "reasoning_probe_accuracy": float(acc["reasoning"]["reasoning"]),
            "lower_task_leakage": float(np.mean(leak)),
        },
        "residual_orthogonality": {
            "lower_feature_r2": float(np.mean(list(r2.values()))),
            "reasoning_lower_r2": float(r2["reasoning"]),
            "offdiag_mean_abs_cosine": float(np.mean(list(cos.values()))),
            "offdiag_max_abs_cosine": float(np.max(list(cos.values()))),
        },
    }
    for exp, vals in metrics.items():
        for name, value in vals.items():
            if not math.isfinite(value):
                raise RunFailure(f"non-finite {exp}.{name}")
    details = {"probe_accuracy": acc, "lower_r2": r2, "abs_cosine": cos}
    return {"metrics": metrics, "details": details}


def _display(run: Path | None) -> str | None:
    if run is None:
        return None
    try:
        return str(run.parent.relative_to(ROOT))
    except ValueError:
        return str(run.parent)


def worst_metrics() -> dict:
    return {exp: dict(vals) for exp, vals in EXPERIMENTS.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "scoring" / f"scores_{SLICE}.json"))
    parser.add_argument("--checkpoints", default=str(DEFAULT_CHECKPOINTS))
    parser.add_argument("--details", default=str(ROOT / "logs" / f"eval_details_{SLICE}.json"))
    parser.add_argument("--full-probe-matrix", action="store_true", help="diagnostic: all 9 task/feature probes")
    args = parser.parse_args()

    output = Path(args.output)
    output.unlink(missing_ok=True)
    methods = discover(Path(args.checkpoints))
    log(f"methods on disk: {list(methods)}")

    loaded: dict[str, list] = {}
    needed = {0}
    for name, runs in methods.items():
        loaded[name] = []
        for run in runs:
            try:
                fm = load_feature_map(run)
                needed |= set(fm["layers"].values())
                loaded[name].append((run, fm, None))
            except RunFailure as exc:
                loaded[name].append((run, None, str(exc)))

    scores = {"_slice": SLICE, "experiments": {exp: {"results": {}} for exp in EXPERIMENTS}}
    details: dict = {"slice": SLICE, "runs": []}
    if methods:
        verify_model()
        hidden = HiddenStates(load_pairs(), load_documents())
        hidden.ensure(needed)
        folds = {t: _fold_split(hidden.pairs[t][1]) for t in TASKS}
        ridge = RidgeR2(hidden)
    for name, runs in loaded.items():
        per_run = []
        for run, fm, error in runs:
            t0 = time.time()
            record = {"method": name, "run": _display(run)}
            if fm is not None:
                record["layers"] = fm["layers"]
                try:
                    result = evaluate_run(fm, hidden, ridge, folds, args.full_probe_matrix)
                    record.update(status="ok", **result)
                except RunFailure as exc:
                    error = str(exc)
                    if exc.details:
                        record["details"] = exc.details
                except Exception as exc:  # noqa: BLE001 - one bad submission must not stop the test
                    error = f"evaluation error: {type(exc).__name__}: {exc}"
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if error is not None:
                record.update(status="failed", reason=error, metrics=worst_metrics())
            record["seconds"] = round(time.time() - t0, 1)
            log(f"{name} {record['run']}: {record['status']} {record.get('reason', '')} "
                + json.dumps(record["metrics"]))
            details["runs"].append(record)
            per_run.append(record["metrics"])
        for exp, worst in EXPERIMENTS.items():
            scores["experiments"][exp]["results"][name] = {
                metric: float(np.mean([m[exp][metric] for m in per_run])) for metric in worst
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    Path(args.details).parent.mkdir(parents=True, exist_ok=True)
    Path(args.details).write_text(json.dumps(details, indent=2, default=str) + "\n")
    log(f"wrote {output}")


if __name__ == "__main__":
    main()
