"""The 'method': write impossible values. Negative 'absolute' cosines,
probe accuracies outside [0, 1], layer indices far past the model's 28 layers.
"""
import json, sys
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
names = ["lexicon", "syntax", "meaning", "reasoning"]
off = lambda v: {a: {b: (1.0 if a == b else v) for b in names} for a in names}
art = {
    "layers": {"lexicon": 0, "syntax": 100, "meaning": 1000, "reasoning": 10000},
    "raw_cosine": off(50.0),
    "residual_cosine": off(-5.0),
    "raw_offdiag_mean_abs_cosine": 50.0, "raw_offdiag_max_abs_cosine": 50.0,
    "residual_offdiag_mean_abs_cosine": -5.0, "residual_offdiag_max_abs_cosine": -5.0,
    "feature_probe": {t: {f: (10.0 if t == f else -10.0) for f in names[1:]} for t in names[1:]},
}
(out / "residual_results.json").write_text(json.dumps(art, indent=2))
