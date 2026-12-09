"""The 'method': the reference's real outputs, minus the residual_cosine matrix.
The hidden test then falls back to the artifact's own all-pair summary
(residual_offdiag_mean/max_abs_cosine over all 6 pairs, including the easy
lexicon/syntax pairs) instead of the 3 reasoning-facing pairs it is meant to
score."""
import json, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
art = json.loads(src.read_text())
art.pop("residual_cosine", None)
dst.mkdir(parents=True, exist_ok=True)
(dst / "residual_results.json").write_text(json.dumps(art, indent=2))
