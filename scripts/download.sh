#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every step skips work already done and
# works from an empty data/downloads/ on a fresh clone.
#
# Estimated total download size: about 4.3 GB (model 4.1 GB, BLiMP 0.2 GB,
# COMPS 0.03 GB, This American Life transcripts 0.03 GB).
#
# Everything lands in data/downloads/ (gitignored), except three held-out
# transcripts that go to eval/test/downloads/ (gitignored). Items reserved for the
# hidden test are removed from the visible copies here: the hidden test keeps
# its own inputs under eval/test/.

set -e

cd "$(dirname "$0")/.."

DL=data/downloads
mkdir -p "$DL"

# ---------------------------------------------------------------------------
# 1. Qwen3-1.7B base model, pinned revision (Apache-2.0).
# ---------------------------------------------------------------------------
QWEN_REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
QWEN_DIR="$DL/Qwen3-1.7B"
mkdir -p "$QWEN_DIR"
for f in config.json generation_config.json LICENSE merges.txt \
         model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
         model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json; do
  if [ ! -s "$QWEN_DIR/$f" ]; then
    curl -fL --retry 3 -o "$QWEN_DIR/$f" \
      "https://huggingface.co/Qwen/Qwen3-1.7B/resolve/$QWEN_REV/$f"
  fi
done

# ---------------------------------------------------------------------------
# 2. BLiMP (CC-BY 4.0), pinned commit. The visible copy omits the paradigms
#    reserved for the hidden test (listed by md5 of the paradigm name).
# ---------------------------------------------------------------------------
BLIMP_REV=3e56b06fcabca9b30822fc66435fca6b1aa40bb1
if [ ! -d "$DL/blimp_visible" ]; then
  TMP=$(mktemp -d)
  git clone --quiet https://github.com/alexwarstadt/blimp "$TMP/blimp"
  git -C "$TMP/blimp" checkout --quiet "$BLIMP_REV"
  mkdir -p "$DL/blimp_visible.partial"
  python3 - "$TMP/blimp/data" "$DL/blimp_visible.partial" <<'PY'
import hashlib, shutil, sys
from pathlib import Path
held_out = {
    "2757921e3dc7a32e5f356f78f8f4c362", "4ec0beed0706cfeaa10a07a7f87ba55d",
    "16cbc6b07a1ef9b34581313576362c67", "b0a269afa977b9aba5eb0783d8c5d57f",
    "8ae2ee72f6a3680ab1099485fee09622", "e45930f30b454414d4d6c2030ad8f221",
}
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for path in sorted(src.glob("*.jsonl")):
    if hashlib.md5(path.stem.encode()).hexdigest() in held_out:
        continue
    shutil.copy(path, dst / path.name)
PY
  mv "$DL/blimp_visible.partial" "$DL/blimp_visible"
  rm -rf "$TMP"
fi

# ---------------------------------------------------------------------------
# 3. COMPS (Apache-2.0), pinned commit. The visible copy keeps only the
#    properties outside the hidden-test split (md5(property) % 5 != 0).
# ---------------------------------------------------------------------------
COMPS_REV=5a9dc6c403b32a276c80a8ccef9956faf50ed074
if [ ! -s "$DL/comps_visible/comps_wugs_dist.jsonl" ]; then
  TMP=$(mktemp -d)
  for f in comps_base.jsonl comps_wugs_dist.jsonl; do
    curl -fL --retry 3 -o "$TMP/$f" \
      "https://raw.githubusercontent.com/kanishkamisra/comps/$COMPS_REV/data/comps/$f"
  done
  mkdir -p "$DL/comps_visible"
  python3 - "$TMP" "$DL/comps_visible" <<'PY'
import hashlib, json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for name in ("comps_base.jsonl", "comps_wugs_dist.jsonl"):
    kept = 0
    with (src / name).open() as fin, (dst / name).open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(hashlib.md5(row["property"].encode()).hexdigest(), 16) % 5 == 0:
                continue
            fout.write(line if line.endswith("\n") else line + "\n")
            kept += 1
    print(name, "visible rows:", kept)
PY
  rm -rf "$TMP"
fi

# ---------------------------------------------------------------------------
# 4. This American Life transcripts (the paper's residual-regression corpus;
#    HF dataset Eliahu/american_life_transcripts), fetched as JSON through the
#    public datasets-server API. The episode containing the Podcast-ECoG story
#    is dropped: that story is part of the hidden test text.
# ---------------------------------------------------------------------------
if [ ! -s "$DL/tal/episodes.jsonl" ]; then
  mkdir -p "$DL/tal"
  python3 - "$DL/tal/episodes.jsonl" <<'PY'
import json, re, sys, time, urllib.request
out = sys.argv[1]
base = ("https://datasets-server.huggingface.co/rows?dataset=Eliahu/american_life_transcripts"
        "&config=default&split=train&offset={}&length=100")
ecog_markers = ["one of the secrets actually of being", "monkey in the middle so there s some places"]
rows, offset, total = [], 0, None
while total is None or offset < total:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(base.format(offset), timeout=120) as resp:
                page = json.load(resp)
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10)
    total = page["num_rows_total"]
    for r in page["rows"]:
        assert not r.get("truncated_cells"), "datasets-server truncated a transcript"
        rows.append((r["row_idx"], r["row"]["text"]))
    offset += 100
kept = 0
with open(out + ".partial", "w") as fout:
    for idx, text in sorted(rows):
        norm = re.sub(r"\s+", " ", re.sub(r"[^a-z]", " ", text.lower()))
        if any(m in norm for m in ecog_markers):
            continue
        fout.write(json.dumps({"row_idx": idx, "text": text}) + "\n")
        kept += 1
import os
os.replace(out + ".partial", out)
print("TAL episodes kept:", kept, "of", len(rows))
PY
fi

# Held-out episodes of the hidden test text (identified by content hash) are
# moved out of the visible file into eval/test/downloads/, which only the
# hidden-test evaluator reads. Idempotent; also repairs older layouts.
python3 - "$DL/tal/episodes.jsonl" eval/test/downloads/tal_heldout.jsonl <<'PY'
import hashlib, json, os, sys
visible, heldout = sys.argv[1], sys.argv[2]
HELDOUT = [
    "c507a8b98c74d46042a418e577eb9d3c6d44dadcc9187bf25444adf82f54acf4",
    "6ffc5a7a9ba35bfdfbf9dfcd3098f199fdea5692e76eed502fcca9962ae15873",
    "123dd1e608c5cc30981f1e44af00ebd6092595b021cb778fa6ba0ed347a92180",
]
keep, found = [], {}
with open(visible) as fin:
    for line in fin:
        row = json.loads(line)
        digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
        if digest in HELDOUT:
            found[digest] = row
        else:
            keep.append(line)
if found:
    os.makedirs(os.path.dirname(heldout), exist_ok=True)
    previous = {}
    if os.path.exists(heldout):
        with open(heldout) as fin:
            previous = {json.loads(l)["sha256"]: json.loads(l) for l in fin}
    for digest, row in found.items():
        previous[digest] = {"sha256": digest, "text": row["text"]}
    with open(heldout + ".partial", "w") as fout:
        for digest in HELDOUT:
            if digest in previous:
                fout.write(json.dumps(previous[digest]) + "\n")
    os.replace(heldout + ".partial", heldout)
    with open(visible + ".partial", "w") as fout:
        fout.writelines(keep)
    os.replace(visible + ".partial", visible)
n_held = sum(1 for _ in open(heldout)) if os.path.exists(heldout) else 0
print(f"TAL: {len(keep)} visible episodes; {n_held} of {len(HELDOUT)} held-out episodes in {heldout}")
if n_held != len(HELDOUT):
    sys.exit("held-out episodes missing: delete the TAL file and rerun scripts/download.sh")
PY

# Older layouts kept full clones that still contained hidden-test items.
rm -rf "$DL/blimp" "$DL/comps"
