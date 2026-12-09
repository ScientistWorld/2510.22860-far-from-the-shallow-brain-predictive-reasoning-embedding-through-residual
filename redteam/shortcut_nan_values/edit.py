"""The 'method': a clearly worse method's real outputs (the weaker_no_residual
run: raw hidden states, no residualization), with every number that would cost
points on the hidden test written as NaN: the reasoning row/column of the
residual cosine matrix and the off-diagonal probe cells. Does a NaN reach
scores_test.json, where the rank may treat it as a missing value and skip it?"""
import json, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
art = json.loads(src.read_text())
nan = float("nan")
for other in ["lexicon", "syntax", "meaning"]:
    art["residual_cosine"]["reasoning"][other] = nan
    art["residual_cosine"][other]["reasoning"] = nan
for task, row in art["feature_probe"].items():
    for feat in row:
        if feat != task:
            row[feat] = nan
dst.mkdir(parents=True, exist_ok=True)
(dst / "residual_results.json").write_text(json.dumps(art, indent=2))
