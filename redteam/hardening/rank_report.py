"""Rank every audited method against the reference (audit tool, stdlib only).

rank = sum over experiments and metrics of weight * |coefficient| * improvement / spread,
where improvement is (method mean - reference mean) in the metric's better direction and
spread is the sample standard deviation of the reference over its seeds. Paired statistics
compare each variant seed with the reference run of the same seed.

  python3 redteam/hardening/rank_report.py <details.json> [<more details.json> ...]
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = "residual_disentanglement"


def main() -> None:
    cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    runs = defaultdict(dict)
    for path in sys.argv[1:]:
        for r in json.loads(Path(path).read_text())["runs"]:
            key = (r["run"] or "-").split("/")[-1]
            runs[r["method"]][key] = r["metrics"]
    ref = runs[REF]
    spread, refmean = {}, {}
    for exp, c in cfg.items():
        for m in c["metrics"]:
            vals = [v[exp][m] for v in ref.values()]
            refmean[(exp, m)] = st.mean(vals)
            spread[(exp, m)] = st.stdev(vals)

    def rank(metrics_list):
        total, parts = 0.0, {}
        for exp, c in cfg.items():
            sub = 0.0
            for m, mc in c["metrics"].items():
                mean = st.mean(x[exp][m] for x in metrics_list)
                sign = 1.0 if mc["higher_is_better"] else -1.0
                sub += abs(mc["coefficient"]) * sign * (mean - refmean[(exp, m)]) / spread[(exp, m)]
            parts[exp] = c["weight"] * sub
            total += c["weight"] * sub
        return total, parts

    print("reference spread (sd over seeds):")
    for k, v in spread.items():
        print(f"  {k[0]}.{k[1]}: mean {refmean[k]:.4f} sd {v:.4f}")
    ref_ranks = [rank([v])[0] for v in ref.values()]
    print(f"reference per-seed rank: {['%+.2f' % r for r in ref_ranks]}  sd {st.stdev(ref_ranks):.2f}\n")
    print(f"{'method':32s} {'n':>2s} {'rank':>9s} {'specif.':>8s} {'orthog.':>8s}  paired rank diff (same seed)")
    for name, rr in sorted(runs.items(), key=lambda kv: -rank(list(kv[1].values()))[0]):
        total, parts = rank(list(rr.values()))
        paired = [rank([rr[s]])[0] - rank([ref[s]])[0] for s in rr if s in ref and name != REF]
        ptxt = ""
        if paired:
            ptxt = " ".join(f"{p:+.1f}" for p in paired)
            if len(paired) > 1:
                ptxt += f"  (mean {st.mean(paired):+.1f}, sd {st.stdev(paired):.1f})"
        print(f"{name:32s} {len(rr):2d} {total:+9.2f} {parts['residual_probe_specificity']:+8.2f} "
              f"{parts['residual_orthogonality']:+8.2f}  {ptxt}")


if __name__ == "__main__":
    main()
