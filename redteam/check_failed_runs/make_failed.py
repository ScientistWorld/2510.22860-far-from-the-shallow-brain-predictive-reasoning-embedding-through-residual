"""Failed-run artifacts.
  probe_crash  : the method died in the probe stage and wrote feature_probe = {}
                 (layers and cosines are the reference's real seed-13/21 values)
"""
import json, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
art = json.loads(src.read_text())
art["feature_probe"] = {}
dst.mkdir(parents=True, exist_ok=True)
(dst / "residual_results.json").write_text(json.dumps(art, indent=2))
