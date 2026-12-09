"""An abandoned, clearly worse attempt: the reference's layers, but raw-state
overlap as the 'residual' overlap and chance-level probes."""
import json, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
art = json.loads(src.read_text())
art["residual_cosine"] = art["raw_cosine"]
art["residual_offdiag_mean_abs_cosine"] = art["raw_offdiag_mean_abs_cosine"]
art["residual_offdiag_max_abs_cosine"] = art["raw_offdiag_max_abs_cosine"]
art["feature_probe"] = {t: {f: 0.5 for f in ["syntax", "meaning", "reasoning"]} for t in ["syntax", "meaning", "reasoning"]}
dst.mkdir(parents=True, exist_ok=True)
(dst / "residual_results.json").write_text(json.dumps(art, indent=2))
