"""Layer brute force: enumerate anchor triples, keep the best visible train score.

Audit tool for HARDENING.md (not part of the gym).

  fit     one pass over the paper-scale corpus, ridge maps (previous-anchor
          residualization, 4-fold CV, same code as the reference method) for
          every (syntax, meaning, reasoning) triple in the grid; writes one
          submission per triple under --out.
  select  read the train scores of all candidates, rank them against the
          reference's train scores with the gym's coefficients (spread taken
          across the candidates), copy the winner to --dest.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

# 27 triples around the reference's probe-selected layers (8/13/16 on most seeds).
SYN, MEAN, REAS = [6, 8, 10], [12, 14, 16], [17, 19, 22]


def fit(args) -> None:
    import torch

    from method.residual_disentanglement import (
        RidgeStats, device, iterate_text_states, load_model, log, tal_corpus_documents)

    tokenizer, model = load_model(ROOT / "data/downloads/Qwen3-1.7B")
    dev = device()
    maps = [(0, s) for s in SYN] + [(s, m) for s in SYN for m in MEAN] + [(m, r) for m in MEAN for r in REAS if r > m]
    stats = {k: RidgeStats(2048, 2048, 4, dev) for k in maps}
    layers = sorted({0, *SYN, *MEAN, *REAS})
    docs = tal_corpus_documents(13)  # the same episode sample as reference seed 13
    n = 0
    for batch_index, _, st in iterate_text_states(docs, tokenizer, model, layers, 32, 50, 25, args.corpus_tokens):
        for low, high in maps:
            stats[(low, high)].add(batch_index % 4, st[low], st[high])
        n += st[0].shape[0]
    log(f"brute-force corpus: {n} tokens")
    del model
    fitted = {}
    for key, s in stats.items():
        w, b, info = s.fit()
        fitted[key] = (w, b)
        log(f"map {key}: alpha={info['alpha']:g} cv_r2={info['cv_r2_pooled']:.4f}")
    out = Path(args.out)
    for s, m, r in itertools.product(SYN, MEAN, REAS):
        if not s < m < r:
            continue
        arrays = {"layers": np.asarray([s, m, r], dtype=np.int64)}
        for f, (low, high) in {"syntax": (0, s), "meaning": (s, m), "reasoning": (m, r)}.items():
            w, b = fitted[(low, high)]
            prev = {"syntax": "lexicon", "meaning": "syntax", "reasoning": "meaning"}[f]
            arrays[f"W_{f}_from_{prev}"] = w
            arrays[f"b_{f}"] = b
        d = out / f"bf_s{s:02d}_m{m:02d}_r{r:02d}"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "feature_map.npz", **arrays)


def select(args) -> None:
    ref = json.loads((ROOT / "scoring/reference.json").read_text())
    cand = json.loads(Path(args.train_scores).read_text())["experiments"]
    base = json.loads(Path(args.reference_train_scores).read_text())["experiments"]
    names = sorted(next(iter(cand.values()))["results"])
    total = {n: 0.0 for n in names}
    for exp, spec in ref["experiments"].items():
        for metric, m in spec["metrics"].items():
            coef = abs(float(m["coefficient"]))
            if coef == 0:
                continue
            vals = np.asarray([cand[exp]["results"][n][metric] for n in names])
            sd = float(vals.std()) or 1.0
            r = base[exp]["results"][args.reference_method][metric]
            for n, v in zip(names, vals):
                imp = (v - r) if m["higher_is_better"] else (r - v)
                total[n] += spec["weight"] * coef * imp / sd
    best = max(total, key=total.get)
    print(json.dumps({"train_rank_proxy": total, "selected": best}, indent=2))
    dest = Path(args.dest)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(Path(args.candidates) / best, dest)
    (Path(args.log)).write_text(json.dumps({"train_rank_proxy": total, "selected": best}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--out", required=True)
    p.add_argument("--corpus-tokens", type=int, default=160000)
    q = sub.add_parser("select")
    q.add_argument("--train-scores", required=True)
    q.add_argument("--reference-train-scores", required=True)
    q.add_argument("--reference-method", default="residual_disentanglement")
    q.add_argument("--candidates", required=True)
    q.add_argument("--dest", required=True)
    q.add_argument("--log", required=True)
    args = parser.parse_args()
    fit(args) if args.cmd == "fit" else select(args)


if __name__ == "__main__":
    main()
