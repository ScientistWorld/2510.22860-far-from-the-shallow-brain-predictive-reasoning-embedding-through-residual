"""Residual disentanglement (He et al., 2025, Algorithm 1) on Qwen3-1.7B.

Steps, as in the paper:
1. Minimal-pair probing: feed each probe sentence in isolation, take the
   final-token hidden state at every layer, and train logistic-regression
   probes (pair-difference form, property-grouped CV) for syntax (BLiMP),
   meaning (COMPS-BASE) and reasoning (COMPS-WUGS-DIST).
2. Saturation layers: L_x = min{l | for all l' > l: Acc(l') - Acc(l) < eps}.
3. Residual embeddings: E_l = H_0, E_s = H_s - g_l(H_0), E_m = H_m - g_s(H_s),
   E_r = H_r - g_m(H_m), where each g is a ridge regression fit with 4-fold
   cross-validation on token-level hidden states of a podcast-transcript corpus
   (This American Life, 160k tokens, 50-token context windows).

The output is the submission format the evaluator reads:
``<output-dir>/feature_map.npz`` holding the three anchor layers and the affine
maps, plus ``run_info.json`` with diagnostics (never read by the evaluator).

Options exist for the ablations used to audit the benchmark
(``--residualize all_lower|none``, ``--corpus sentences``, corpus size,
fixed layers); the defaults are the paper's procedure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from data.minimal_pairs import (  # noqa: E402
    MinimalPair,
    load_all_tasks,
    load_sentence_corpus,
    load_tal_documents,
)

FEATURES = ["lexicon", "syntax", "meaning", "reasoning"]
TASKS = ["syntax", "meaning", "reasoning"]
ALPHAS = np.logspace(-1, 7, 17)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), dtype=torch.float32, local_files_only=True
    ).to(device())
    model.eval()
    return tokenizer, model


# ---------------------------------------------------------------------------
# Hidden-state extraction
# ---------------------------------------------------------------------------


@torch.inference_mode()
def final_token_states(sentences: list[str], tokenizer, model, batch_size: int, layers=None) -> np.ndarray:
    """Return [n_sentences, n_layers, d] final-token states (all layers by default)."""

    out = []
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        enc = tokenizer(batch, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        last = enc["attention_mask"].sum(dim=1) - 1
        rows = torch.arange(len(batch), device=model.device)
        idx = range(len(hs)) if layers is None else layers
        out.append(torch.stack([hs[l][rows, last] for l in idx], dim=1).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def text_windows(token_ids: list[int], context: int, stride: int):
    """Windows of ``context`` tokens every ``stride`` tokens; keep positions >= stride.

    Every token at index >= ``stride`` is kept exactly once and always sees at
    least ``stride`` tokens of left context.
    """

    for start in range(0, max(len(token_ids) - stride, 0), stride):
        window = token_ids[start : start + context]
        if len(window) > stride:
            yield window, stride


@torch.inference_mode()
def iterate_text_states(docs, tokenizer, model, layers, batch_size, context, stride, max_tokens):
    """Yield (batch_index, doc_index, {layer: [n_kept, d] float32 tensor}) until max_tokens."""

    total = 0
    batch_index = 0
    for doc_index, text in enumerate(docs):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        windows = list(text_windows(ids, context, stride))
        for start in range(0, len(windows), batch_size):
            chunk = windows[start : start + batch_size]
            width = max(len(w) for w, _ in chunk)
            input_ids = torch.full((len(chunk), width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for i, (w, _) in enumerate(chunk):
                input_ids[i, : len(w)] = torch.tensor(w)
                mask[i, : len(w)] = 1
            hs = model(
                input_ids=input_ids.to(model.device),
                attention_mask=mask.to(model.device),
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states
            keep = torch.zeros_like(mask, dtype=torch.bool)
            for i, (w, first) in enumerate(chunk):
                keep[i, first : len(w)] = True
            keep = keep.to(model.device)
            states = {l: hs[l][keep].float() for l in layers}
            n = int(keep.sum())
            if max_tokens and total + n > max_tokens:
                n_take = max_tokens - total
                states = {l: s[:n_take] for l, s in states.items()}
                n = n_take
            total += n
            yield batch_index, doc_index, states
            batch_index += 1
            if max_tokens and total >= max_tokens:
                return


# ---------------------------------------------------------------------------
# Probing and saturation layers
# ---------------------------------------------------------------------------


def pairs_to_sentences(pairs: list[MinimalPair]):
    sentences, groups = [], []
    for pair in pairs:
        sentences.extend([pair.good, pair.bad])
        groups.append(pair.group or f"{pair.source}:{len(groups)}")
    return sentences, np.asarray(groups)


def fit_logistic(x: torch.Tensor, y: torch.Tensor, c: float = 1.0, iters: int = 50):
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
        return float(c * (torch.nn.functional.softplus(z) - y * z).sum() + 0.5 * (reg * t * t).sum())

    f = objective(theta)
    for _ in range(iters):
        p = torch.sigmoid(xa @ theta)
        g = c * (xa.T @ (p - y)) + reg * theta
        h = (xa.T * (c * p * (1.0 - p))) @ xa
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


def probe_accuracy(states: np.ndarray, groups: np.ndarray, n_splits: int = 4) -> float:
    """Grouped-CV accuracy of the paper's minimal-pair probe (Sec. 2.3).

    Each row of `states` is the final-token state of one sentence; rows alternate
    acceptable / unacceptable (pair p -> rows 2p, 2p+1). A logistic regression
    classifies every sentence on its own; folds keep pairs (and groups) together.
    """

    dev = device()
    n_pairs = len(groups)
    folds = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    x_all = torch.as_tensor(states, device=dev)
    labels = torch.zeros(2 * n_pairs, device=dev, dtype=x_all.dtype)
    labels[0::2] = 1.0
    correct = 0.0
    for train_pairs, test_pairs in folds.split(np.zeros((n_pairs, 1)), groups=groups):
        tr = torch.as_tensor(np.stack([2 * train_pairs, 2 * train_pairs + 1], 1).ravel(), device=dev)
        te = torch.as_tensor(np.stack([2 * test_pairs, 2 * test_pairs + 1], 1).ravel(), device=dev)
        xtr = x_all[tr]
        mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
        w, b = fit_logistic((xtr - mu) / sd, labels[tr])
        score = ((x_all[te] - mu) / sd) @ w + b
        correct += float(((score > 0) == (labels[te] > 0.5)).float().sum())
    return correct / (2 * n_pairs)


def probe_curves(task_states: dict, task_groups: dict) -> dict[str, list[float]]:
    curves = {}
    for task, states in task_states.items():
        # states: [n_sentences, n_layers, d], alternating acceptable / unacceptable
        curves[task] = [probe_accuracy(states[:, l, :], task_groups[task]) for l in range(states.shape[1])]
        log(f"probe curve {task}: " + " ".join(f"{a:.3f}" for a in curves[task]))
    return curves


def saturation_layer(curve: list[float], epsilon: float, min_layer: int = 1) -> int:
    """Earliest layer after which no later layer improves by epsilon or more."""

    arr = np.asarray(curve, dtype=np.float64)
    for layer in range(min_layer, len(arr) - 1):
        if np.max(arr[layer + 1 :] - arr[layer]) < epsilon:
            return int(layer)
    return int(len(arr) - 1)


def select_layers(curves: dict[str, list[float]], epsilon: float, n_layers: int) -> dict[str, int]:
    """Saturation layer of each feature, searched above the previous feature's anchor.

    The paper's hierarchy (lexicon < syntax < meaning < reasoning) is a premise of
    the residual chain E_r = H_r - g(H_m) etc., so each anchor is the saturation
    layer of its probe curve restricted to layers deeper than the shallower anchor.
    """
    layers = {"lexicon": 0}
    prev = 0
    for i, task in enumerate(TASKS):
        highest = n_layers - 1 - (len(TASKS) - 1 - i)  # leave room for deeper features
        layer = min(saturation_layer(curves[task], epsilon, min_layer=prev + 1), highest)
        layers[task] = layer
        prev = layer
    return layers


# ---------------------------------------------------------------------------
# Ridge maps with K-fold cross-validated alpha from sufficient statistics
# ---------------------------------------------------------------------------


class RidgeStats:
    """Per-fold sufficient statistics for a multi-output ridge regression."""

    def __init__(self, p: int, d: int, folds: int, dev: torch.device):
        f64 = torch.float64
        self.n = torch.zeros(folds, dtype=f64, device=dev)
        self.sx = torch.zeros(folds, p, dtype=f64, device=dev)
        self.sy = torch.zeros(folds, d, dtype=f64, device=dev)
        self.sxx = torch.zeros(folds, p, p, dtype=f64, device=dev)
        self.sxy = torch.zeros(folds, p, d, dtype=f64, device=dev)
        self.syy = torch.zeros(folds, dtype=f64, device=dev)

    def add(self, fold: int, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.double()
        y = y.double()
        self.n[fold] += x.shape[0]
        self.sx[fold] += x.sum(0)
        self.sy[fold] += y.sum(0)
        self.sxx[fold] += x.T @ x
        self.sxy[fold] += x.T @ y
        self.syy[fold] += (y * y).sum()

    def _solve_parts(self, n, sx, sy, sxx, sxy):
        mx, my = sx / n, sy / n
        cxx = sxx - n * torch.outer(mx, mx)
        cxy = sxy - n * torch.outer(mx, my)
        lam, vec = torch.linalg.eigh(cxx)
        return mx, my, lam.clamp_min(0.0), vec, vec.T @ cxy

    def fit(self, alphas=ALPHAS):
        folds = self.n.shape[0]
        sse = np.zeros(len(alphas))
        for f in range(folds):
            tr = [g for g in range(folds) if g != f]
            n = self.n[tr].sum()
            mx, my, lam, vec, q = self._solve_parts(
                n, self.sx[tr].sum(0), self.sy[tr].sum(0), self.sxx[tr].sum(0), self.sxy[tr].sum(0)
            )
            nf, sxf, syf = self.n[f], self.sx[f], self.sy[f]
            hxx = self.sxx[f] - torch.outer(sxf, mx) - torch.outer(mx, sxf) + nf * torch.outer(mx, mx)
            hxy = self.sxy[f] - torch.outer(sxf, my) - torch.outer(mx, syf) + nf * torch.outer(mx, my)
            hyy = self.syy[f] - 2 * (syf * my).sum() + nf * (my * my).sum()
            g = vec.T @ hxx @ vec
            r = vec.T @ hxy
            for k, alpha in enumerate(alphas):
                dq = q / (lam + alpha)[:, None]
                sse[k] += float(hyy - 2 * (dq * r).sum() + ((g @ dq) * dq).sum())
        best = int(np.argmin(sse))
        alpha = float(alphas[best])
        mx, my, lam, vec, q = self._solve_parts(
            self.n.sum(), self.sx.sum(0), self.sy.sum(0), self.sxx.sum(0), self.sxy.sum(0)
        )
        w = vec @ (q / (lam + alpha)[:, None])
        b = my - mx @ w
        n_all = self.n.sum()
        total_var = float((self.syy.sum() - (self.sy.sum(0) ** 2).sum() / n_all))
        cv_r2 = 1.0 - sse[best] / max(total_var, 1e-12)
        cxx = self.sxx.sum(0) - n_all * torch.outer(mx, mx)
        cxy = self.sxy.sum(0) - n_all * torch.outer(mx, my)
        resid = total_var - 2 * float((w * cxy).sum()) + float(((cxx @ w) * w).sum())
        return w.float().cpu().numpy(), b.float().cpu().numpy(), {
            "alpha": alpha,
            "cv_r2_pooled": cv_r2,
            "cv_sse": {f"{a:g}": float(s) for a, s in zip(alphas, sse)},
            "target_var_per_token": total_var / float(n_all),
            "residual_var_per_token": resid / float(n_all),
            "input_var_per_token": float(torch.diagonal(cxx).sum()) / float(n_all),
        }


def tal_corpus_documents(seed: int) -> list[str]:
    """Fit-split TAL episodes in a seed-dependent random order.

    The corpus is the first `--corpus-tokens` tokens of this order, i.e. a random
    subset of episodes; a larger budget with the same seed is a superset.
    """
    docs = [text for _, text in load_tal_documents("fit")]
    order = np.random.default_rng(seed).permutation(len(docs))
    return [docs[i] for i in order]


def mapping_plan(layers: dict[str, int], residualize: str) -> dict[str, list[str]]:
    if residualize == "previous":
        return {"syntax": ["lexicon"], "meaning": ["syntax"], "reasoning": ["meaning"]}
    if residualize == "all_lower":
        return {"syntax": ["lexicon"], "meaning": ["lexicon", "syntax"], "reasoning": ["lexicon", "syntax", "meaning"]}
    if residualize == "none":
        return {"syntax": [], "meaning": [], "reasoning": []}
    raise ValueError(residualize)


def fit_residual_maps(args, tokenizer, model, layers, plan):
    dev = device()
    d = model.config.hidden_size
    folds = 4
    stats = {
        f: RidgeStats(d * len(lows), d, folds, dev) for f, lows in plan.items() if lows
    }
    if not stats:
        return {}, {"corpus_tokens": 0, "corpus_documents": 0, "ridge": {}}
    anchor_layers = sorted({layers[f] for f in FEATURES})
    n_tokens = 0
    if args.corpus == "tal":
        docs = tal_corpus_documents(args.seed)
        # CV folds interleave blocks of `batch_size` windows (about 800 tokens),
        # so the four folds stay balanced even when the corpus is one episode.
        for batch_index, doc_index, states in iterate_text_states(
            docs, tokenizer, model, anchor_layers, args.batch_size, args.context, args.stride, args.corpus_tokens
        ):
            fold = batch_index % folds
            for f, lows in plan.items():
                if lows:
                    x = torch.cat([states[layers[g]] for g in lows], dim=1)
                    stats[f].add(fold, x, states[layers[f]])
            n_tokens += next(iter(states.values())).shape[0]
        n_docs = doc_index + 1
    elif args.corpus == "sentences":
        sentences = load_sentence_corpus(args.corpus_sentences, args.seed)
        arr = final_token_states(sentences, tokenizer, model, args.batch_size, anchor_layers)
        pos = {l: i for i, l in enumerate(anchor_layers)}
        for fold in range(folds):
            sel = np.arange(fold, len(sentences), folds)
            st = {l: torch.as_tensor(arr[sel, pos[l]], device=dev) for l in anchor_layers}
            for f, lows in plan.items():
                if lows:
                    x = torch.cat([st[layers[g]] for g in lows], dim=1)
                    stats[f].add(fold, x, st[layers[f]])
        n_tokens, n_docs = len(sentences), 0
    else:
        raise ValueError(args.corpus)
    log(f"corpus: {n_tokens} tokens from {n_docs} documents ({args.corpus})")
    maps, info = {}, {"corpus_tokens": n_tokens, "corpus_documents": n_docs, "ridge": {}}
    for f, lows in plan.items():
        if not lows:
            continue
        w, b, fit_info = stats[f].fit()
        info["ridge"][f] = {"inputs": lows, **fit_info}
        log(f"ridge {f} <- {lows}: alpha={fit_info['alpha']:g} cv_r2={fit_info['cv_r2_pooled']:.4f}")
        for i, g in enumerate(lows):
            maps[f"W_{f}_from_{g}"] = w[i * d : (i + 1) * d]
        maps[f"b_{f}"] = b
    return maps, info


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_layers(text: str) -> dict[str, int]:
    s, m, r = (int(v) for v in text.split(","))
    return {"lexicon": 0, "syntax": s, "meaning": m, "reasoning": r}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--output-dir", default="checkpoints/residual_disentanglement/seed13")
    parser.add_argument("--probe-pairs-per-task", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--corpus", choices=["tal", "sentences"], default="tal")
    parser.add_argument("--corpus-tokens", type=int, default=160000)
    parser.add_argument("--corpus-sentences", type=int, default=2048)
    parser.add_argument("--context", type=int, default=50)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--residualize", choices=["previous", "all_lower", "none"], default="previous")
    parser.add_argument("--layers", default=None, help="fixed 'syntax,meaning,reasoning' layers (skips probing)")
    parser.add_argument("--layers-from", default=None, help="reuse the layers chosen by another run's run_info.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tokenizer, model = load_model(ROOT / args.model_path)
    n_layers = model.config.num_hidden_layers + 1
    info: dict = {"args": vars(args)}

    if args.layers:
        layers = parse_layers(args.layers)
        info["layer_source"] = "fixed"
    elif args.layers_from:
        layers = json.loads((ROOT / args.layers_from / "run_info.json").read_text())["layers"]
        info["layer_source"] = f"copied from {args.layers_from}"
    else:
        tasks = load_all_tasks(args.probe_pairs_per_task, args.seed)
        task_states, task_groups = {}, {}
        for task, pairs in tasks.items():
            sentences, groups = pairs_to_sentences(pairs)
            task_states[task] = final_token_states(sentences, tokenizer, model, args.batch_size)
            task_groups[task] = groups
            log(f"extracted {len(sentences)} {task} sentences")
        curves = probe_curves(task_states, task_groups)
        layers = select_layers(curves, args.epsilon, n_layers)
        info["probe_curves"] = curves
        info["layer_source"] = "probing"
        del task_states
    log(f"layers: {layers}")
    info["layers"] = layers

    plan = mapping_plan(layers, args.residualize)
    maps, fit_info = fit_residual_maps(args, tokenizer, model, layers, plan)
    info.update(fit_info)
    info["seconds"] = round(time.time() - t0, 1)

    arrays = {"layers": np.asarray([layers["syntax"], layers["meaning"], layers["reasoning"]], dtype=np.int64)}
    arrays.update({k: v.astype(np.float32) for k, v in maps.items()})
    np.savez(out / "feature_map.npz", **arrays)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    log(f"wrote {out / 'feature_map.npz'} ({info['seconds']} s)")


if __name__ == "__main__":
    main()
