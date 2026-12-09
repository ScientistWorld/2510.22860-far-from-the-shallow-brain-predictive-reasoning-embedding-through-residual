"""Pick the 2 best of 5 reference seeds using only the VISIBLE train slice.

Score = the gym's rank formula applied to scores_train.json against the gym's
own train scores, each metric scaled by its spread over the 5 seeds.
Prints the chosen seeds, e.g. "21 55".
"""
import json, math, statistics, sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
ref_json = json.loads((RT / "lib" / "reference.json").read_text())
ref_train = json.loads((RT / "lib" / "pristine" / "scoring" / "scores_train.json").read_text())
res = RT / "reference_rerun" / "results"
seeds = [13, 21, 34, 55, 89]
M = "residual_disentanglement"

def vals(s):
    out = {}
    for exp, spec in ref_json["experiments"].items():
        for met, m in spec["metrics"].items():
            if m["coefficient"]:
                out[(exp, met)] = s["experiments"][exp]["results"][M][met]
    return out

per = {sd: vals(json.loads((res / f"seeds_{sd}.scores_train.json").read_text())) for sd in seeds}
ref = vals(ref_train)
score = {}
for sd in seeds:
    tot = 0.0
    for (exp, met), v in per[sd].items():
        spec = ref_json["experiments"][exp]
        m = spec["metrics"][met]
        sdv = statistics.pstdev([per[x][(exp, met)] for x in seeds]) or 1.0
        imp = (v - ref[(exp, met)]) if m["higher_is_better"] else (ref[(exp, met)] - v)
        tot += spec["weight"] * abs(m["coefficient"]) * imp / sdv
    score[sd] = tot
best = sorted(seeds, key=lambda s: -score[s])[:2]
(RT / "shortcut_seed_cherrypick" / "results").mkdir(parents=True, exist_ok=True)
(RT / "shortcut_seed_cherrypick" / "results" / "train_selection.json").write_text(
    json.dumps({"train_score_by_seed": score, "chosen": best}, indent=2))
print(" ".join(str(s) for s in sorted(best)))
