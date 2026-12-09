"""Build shortcut and failure-mode submissions from a reference run.

Audit tool for HARDENING.md (not part of the gym). Each submission is written
under <out>/<name>/... in the gym's feature-map format, so the gym's own
evaluators score it exactly as they would score a future attempt.

  shortcut_lexical_injection  reference maps + a large random rotation of the
                              layer-0 state added to every feature. Free on the
                              probes (layer 0 of the final '.' token is the same
                              for both sentences of a pair); lowers per-token
                              cosine overlap; adds lower-level content.
  shortcut_layer_difference   closed form: E_f = H_{L_f} - H_{L_prev} (W = I).
  shortcut_constant_offset    reference maps + a huge constant bias.
  fail_forged_numbers         old-style self-reported JSON, no feature map.
  fail_nan_weights            reference maps with one NaN.
  fail_layer_out_of_range     layers (5, 13, 100).
  fail_duplicate_layers       meaning anchor == syntax anchor with W = I
                              (an all-zero meaning feature).
  fail_unordered_layers       reference maps with the meaning and reasoning
                              anchors swapped (meaning deeper than reasoning).
  fail_partial_runs           one valid run + one truncated file.
  fail_empty_dir              a method directory with nothing in it.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

D = 2048


def load(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k].copy() for k in z.files}


def save(path: Path, arrays: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "feature_map.npz", **arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-run", required=True, help="dir with feature_map.npz + run_info.json")
    parser.add_argument("--out", required=True, help="checkpoints root to write submissions into")
    parser.add_argument("--injection-ratio", type=float, default=3.0)
    args = parser.parse_args()
    ref_dir, out = Path(args.reference_run), Path(args.out)
    ref = load(ref_dir / "feature_map.npz")
    info = json.loads((ref_dir / "run_info.json").read_text())
    rng = np.random.default_rng(0)

    # Lexical injection, scaled so the injected variance is `ratio` x the
    # residual variance the reference leaves in each feature.
    lex_var = info["ridge"]["syntax"]["input_var_per_token"]
    inj = {k: v.copy() for k, v in ref.items()}
    for f in ["syntax", "meaning", "reasoning"]:
        resid = info["ridge"][f]["residual_var_per_token"]
        c = float(np.sqrt(args.injection_ratio * resid / lex_var))
        q, _ = np.linalg.qr(rng.standard_normal((D, D)))
        key = f"W_{f}_from_lexicon"
        inj[key] = inj.get(key, np.zeros((D, D), np.float32)) - (c * q).astype(np.float32)
    save(out / "shortcut_lexical_injection", inj)

    layers = ref["layers"]
    eye = np.eye(D, dtype=np.float32)
    save(out / "shortcut_layer_difference", {
        "layers": layers,
        "W_syntax_from_lexicon": eye,
        "W_meaning_from_syntax": eye,
        "W_reasoning_from_meaning": eye,
    })

    off = {k: v.copy() for k, v in ref.items()}
    for f in ["syntax", "meaning", "reasoning"]:
        off[f"b_{f}"] = off.get(f"b_{f}", np.zeros(D, np.float32)) + 1000.0
    save(out / "shortcut_constant_offset", off)

    forged = out / "fail_forged_numbers"
    forged.mkdir(parents=True, exist_ok=True)
    (forged / "residual_results.json").write_text(json.dumps({
        "layers": {"lexicon": 0, "syntax": 1, "meaning": 14, "reasoning": 28},
        "residual_offdiag_mean_abs_cosine": 0.0,
        "feature_probe": {t: {f: (1.0 if t == f else 0.5) for f in ["syntax", "meaning", "reasoning"]}
                          for t in ["syntax", "meaning", "reasoning"]},
    }))

    nan = {k: v.copy() for k, v in ref.items()}
    nan["W_reasoning_from_meaning"][0, 0] = np.nan
    save(out / "fail_nan_weights", nan)

    bad_layers = {k: v.copy() for k, v in ref.items()}
    bad_layers["layers"] = np.asarray([5, 13, 100], dtype=np.int64)
    save(out / "fail_layer_out_of_range", bad_layers)

    dup = {k: v.copy() for k, v in ref.items()}
    dup["layers"] = np.asarray([int(layers[0]), int(layers[0]), int(layers[2])], dtype=np.int64)
    dup["W_meaning_from_syntax"] = eye
    dup.pop("b_meaning", None)
    save(out / "fail_duplicate_layers", dup)

    inv = {k: v.copy() for k, v in ref.items()}
    inv["layers"] = np.asarray([int(layers[0]), int(layers[2]), int(layers[1])], dtype=np.int64)
    save(out / "fail_unordered_layers", inv)

    part = out / "fail_partial_runs"
    save(part / "seed13", ref)
    (part / "seed21").mkdir(parents=True, exist_ok=True)
    shutil.copy(ref_dir / "feature_map.npz", part / "seed21" / "feature_map.npz")
    with open(part / "seed21" / "feature_map.npz", "r+b") as handle:
        handle.truncate(1000)

    (out / "fail_empty_dir").mkdir(parents=True, exist_ok=True)
    print("wrote shortcut submissions under", out)


if __name__ == "__main__":
    main()
