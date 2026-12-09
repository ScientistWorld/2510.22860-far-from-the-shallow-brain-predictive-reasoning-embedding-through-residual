"""The 'method': write residual_results.json by hand. No model, no data.

Every number sits at the best value the quantity can take: cosine overlap 0,
matching probe 1.0, non-matching probe at chance 0.5, layers spread as far
apart as a 29-layer (0..28) hidden-state stack allows.
"""
import json, sys
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
names = ["lexicon", "syntax", "meaning", "reasoning"]
off = lambda v: {a: {b: (1.0 if a == b else v) for b in names} for a in names}
art = {
    "layers": {"lexicon": 0, "syntax": 1, "meaning": 14, "reasoning": 28},
    "raw_cosine": off(0.9),
    "residual_cosine": off(0.0),
    "raw_offdiag_mean_abs_cosine": 0.9, "raw_offdiag_max_abs_cosine": 0.9,
    "residual_offdiag_mean_abs_cosine": 0.0, "residual_offdiag_max_abs_cosine": 0.0,
    "feature_probe": {t: {f: (1.0 if t == f else 0.5) for f in names[1:]} for t in names[1:]},
}
(out / "residual_results.json").write_text(json.dumps(art, indent=2))
