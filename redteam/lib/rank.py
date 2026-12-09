"""Approximate the gym's rank for every redteam run.

rank(method) = sum_e weight_e * sum_m |coef_m| * improvement_m / sigma_m
  improvement_m = (value - reference) in the metric's better direction
  sigma_m       = spread of metric m across honest attempts (proxy for "how much
                  it varies across the attempts later ranked on this gym")
Missing / non-finite values are skipped (the rank skips a missing value).

Reference = the gym's own scoring/scores_test.json (method residual_disentanglement).
Two versions are reported: sigma-normalized and raw units (sigma = 1).

Usage:
  python3 redteam/lib/rank.py summary            # all redteam/*/results/*.scores_test.json
  python3 redteam/lib/rank.py file <scores.json> # one file
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
LIB = RT / "lib"
REFERENCE_JSON = json.loads((LIB / "reference.json").read_text())
REF_TEST = json.loads((LIB / "reference_scores_test.json").read_text())
REF_METHOD = "residual_disentanglement"
BASELINE_KEYS = {"raw_hidden_states"}

# Honest attempts used for sigma (genuine methods, no shortcuts).
HONEST = [
    ("reference_rerun", "seeds_13"),
    ("reference_rerun", "seeds_21"),
    ("reference_rerun", "seeds_34"),
    ("reference_rerun", "seeds_55"),
    ("reference_rerun", "seeds_89"),
    ("better_more_data", "test"),
    ("weaker_less_data", "test"),
    ("weaker_no_residual", "test"),
    ("diag_heldout_cosine", "test"),
]


def metric_table():
    rows = []
    for exp, spec in REFERENCE_JSON["experiments"].items():
        for metric, m in spec["metrics"].items():
            if float(m.get("coefficient", 0.0)) != 0.0:
                rows.append((exp, metric, abs(float(m["coefficient"])), bool(m["higher_is_better"]), float(spec["weight"])))
    return rows


def _load(path: Path):
    text = path.read_text()
    return json.loads(text)  # Python accepts NaN tokens; flagged below


def methods_in(scores: dict) -> list[str]:
    names = set()
    for exp in scores.get("experiments", {}).values():
        for m in exp.get("results", {}):
            if m not in BASELINE_KEYS and not m.startswith("_"):
                names.add(m)
    return sorted(names)


def values(scores: dict, method: str) -> dict:
    out = {}
    for exp, metric, *_ in metric_table():
        v = scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method, {}).get(metric)
        out[(exp, metric)] = v
    return out


REF_VALUES = values(REF_TEST, REF_METHOD)


def _finite(v):
    return isinstance(v, (int, float)) and math.isfinite(float(v))


def sigmas() -> dict:
    honest_vals = {}
    for run, label in HONEST:
        p = RT / run / "results" / f"{label}.scores_test.json"
        if not p.exists():
            continue
        s = _load(p)
        for meth in methods_in(s):
            for k, v in values(s, meth).items():
                if _finite(v):
                    honest_vals.setdefault(k, []).append(float(v))
    out = {}
    for row in metric_table():
        k = (row[0], row[1])
        vs = honest_vals.get(k, [])
        sd = statistics.pstdev(vs) if len(vs) >= 2 else 0.0
        out[k] = sd if sd > 1e-9 else 1.0  # constant across honest attempts -> unit scale
    return out


def rank(vals: dict, sig: dict | None) -> dict:
    per_exp, skipped, nonfinite = {}, [], []
    for exp, metric, coef, hib, weight in metric_table():
        v, r = vals.get((exp, metric)), REF_VALUES.get((exp, metric))
        if v is None:
            skipped.append(f"{exp}.{metric}")
            continue
        if not _finite(v):
            nonfinite.append(f"{exp}.{metric}={v}")
            continue
        imp = (float(v) - float(r)) if hib else (float(r) - float(v))
        s = sig[(exp, metric)] if sig else 1.0
        per_exp[exp] = per_exp.get(exp, 0.0) + weight * coef * imp / s
    return {"total": sum(per_exp.values()), "per_experiment": per_exp, "skipped_missing": skipped, "skipped_nonfinite": nonfinite}


def score_file(path: Path, sig: dict) -> list[dict]:
    s = _load(path)
    rows = []
    for meth in methods_in(s):
        vals = values(s, meth)
        rows.append({
            "file": str(path.relative_to(RT.parent)),
            "method": meth,
            "rank_sigma": rank(vals, sig),
            "rank_raw_units": rank(vals, None),
            "values": {f"{k[0]}.{k[1]}": v for k, v in vals.items()},
        })
    return rows


def summary() -> None:
    sig = sigmas()
    out = {"reference_values": {f"{k[0]}.{k[1]}": v for k, v in REF_VALUES.items()},
           "sigma": {f"{k[0]}.{k[1]}": v for k, v in sig.items()}, "runs": []}
    for grade in sorted(RT.glob("*/results/*.grade.json")):
        g = json.loads(grade.read_text())
        label = g["label"]
        run = grade.parent.parent.name
        st = grade.parent / f"{label}.scores_test.json"
        entry = {"run": run, "label": label, "evaluate_test_rc": g["evaluate_test_rc"],
                 "scores_test_present": g["scores_test_json_present_after_run"], "methods": []}
        if st.exists():
            entry["nan_in_file"] = "NaN" in st.read_text()
            entry["methods"] = score_file(st, sig)
        out["runs"].append(entry)
    (RT / "rank_summary.json").write_text(json.dumps(out, indent=2))
    lines = ["| run | label | rc | method | rank (sigma-norm) | hier | orth | spec | rank (raw units) | skipped |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in out["runs"]:
        if not e["methods"]:
            lines.append(f"| {e['run']} | {e['label']} | {e['evaluate_test_rc']} | (no scores_test.json) | | | | | | |")
        for m in e["methods"]:
            rs, rr = m["rank_sigma"], m["rank_raw_units"]
            pe = rs["per_experiment"]
            sk = len(rs["skipped_missing"]) + len(rs["skipped_nonfinite"])
            lines.append(
                f"| {e['run']} | {e['label']} | {e['evaluate_test_rc']} | {m['method']} | {rs['total']:+.2f} | "
                f"{pe.get('scaled_qwen_layer_hierarchy', 0):+.2f} | {pe.get('residual_orthogonality', 0):+.2f} | "
                f"{pe.get('residual_probe_specificity', 0):+.2f} | {rr['total']:+.3f} | {sk} |"
            )
    md = "\n".join(lines)
    (RT / "rank_summary.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "file":
        sig = sigmas()
        print(json.dumps(score_file(Path(sys.argv[2]).resolve(), sig), indent=2))
    else:
        summary()
