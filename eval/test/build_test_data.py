"""Provenance script for the hidden test inputs in eval/test/data/.

This script was run once, on a machine holding the *unpruned* public sources,
to write the committed files in eval/test/data/. It is kept here (and only
here) so the construction of the hidden test is auditable. It is never run by
the evaluator and nothing outside eval/test/ may import it.

Sources (all public):
  * BLiMP (CC-BY 4.0)            https://github.com/alexwarstadt/blimp
  * COMPS (Apache-2.0)           https://github.com/kanishkamisra/comps
  * Podcast ECoG transcript (CC0) s3://openneuro.org/ds005574/stimuli/podcast_transcript.csv
  * This American Life transcripts (HF: Eliahu/american_life_transcripts),
    used only by hash; the text itself is never copied into this repository.

Usage (paths point at unpruned copies of the sources):
  python3 eval/test/build_test_data.py --blimp-dir <blimp/data> \
      --comps-dir <comps/data/comps> --podcast-csv <podcast_transcript.csv> \
      --tal-rows <dir with rows_*.json from the datasets-server API>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data"

# Held-out BLiMP paradigms: the *_2 / sibling templates of the visible
# agreement paradigms. These files are deleted from the visible download.
TEST_BLIMP = [
    "regular_plural_subject_verb_agreement_2",
    "irregular_plural_subject_verb_agreement_2",
    "anaphor_gender_agreement",
    "determiner_noun_agreement_2",
    "determiner_noun_agreement_irregular_2",
    "determiner_noun_agreement_with_adj_2",
]
PAIRS_PER_TASK = 1200
# Nonce words never used by COMPS (COMPS uses wug/fep/blicket/dax).
TEST_NONCE = [
    "glorp", "snib", "trelk", "vosh", "mipple", "quan", "brix", "zorf",
    "plim", "tazzle", "korb", "nendle", "frup", "yatt", "domp", "skeel",
]
COMPS_NONCE = ["wug", "fep", "blicket", "dax"]
# Secret held-out TAL rows (identified at test time by text hash only).
SECRET_TAL_ROWS = [137, 286, 419]
ECOG_EPISODE_ROW = 500  # contains the Podcast-ECoG story; removed from the visible corpus


def is_test_property(prop: str) -> bool:
    return int(hashlib.md5(prop.encode("utf-8")).hexdigest(), 16) % 5 == 0


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_syntax(blimp_dir: Path, rng: random.Random) -> list[dict]:
    per = PAIRS_PER_TASK // len(TEST_BLIMP)
    rows = []
    for name in TEST_BLIMP:
        items = list(read_jsonl(blimp_dir / f"{name}.jsonl"))
        rng.shuffle(items)
        for item in items[:per]:
            rows.append({
                "good": item["sentence_good"],
                "bad": item["sentence_bad"],
                "group": f"{name}:{item['pairID']}",
            })
    return rows


def build_meaning(comps_dir: Path, rng: random.Random) -> list[dict]:
    seen = set()
    pool = []
    for row in read_jsonl(comps_dir / "comps_base.jsonl"):
        if not is_test_property(row["property"]):
            continue
        good = f"{row['prefix_acceptable']} {row['property_phrase']}"
        bad = f"{row['prefix_unacceptable']} {row['property_phrase']}"
        good = good[0].upper() + good[1:]
        bad = bad[0].upper() + bad[1:]
        if (good, bad) in seen:
            continue
        seen.add((good, bad))
        pool.append({"good": good, "bad": bad, "group": row["property"]})
    rng.shuffle(pool)
    return pool[:PAIRS_PER_TASK]


def _renonce(text: str, mapping: dict[str, str]) -> str:
    def repl(match: re.Match) -> str:
        word = match.group(0)
        new = mapping[word.lower()]
        return new.capitalize() if word[0].isupper() else new

    pattern = r"\b(" + "|".join(COMPS_NONCE) + r")\b"
    return re.sub(pattern, repl, text, flags=re.IGNORECASE)


def build_reasoning(comps_dir: Path, rng: random.Random) -> list[dict]:
    pool = []
    seen = set()
    for row in read_jsonl(comps_dir / "comps_wugs_dist.jsonl"):
        if not is_test_property(row["property"]):
            continue
        good = f"{row['prefix_acceptable']} {row['property_phrase']}"
        bad = f"{row['prefix_unacceptable']} {row['property_phrase']}"
        if (good, bad) in seen:
            continue
        seen.add((good, bad))
        pool.append((good, bad, row["property"], row["nonsense_words"]))
    rng.shuffle(pool)
    rows = []
    for good, bad, prop, nonce in pool[:PAIRS_PER_TASK]:
        new_words = rng.sample(TEST_NONCE, len(COMPS_NONCE))
        mapping = dict(zip(COMPS_NONCE, new_words))
        rows.append({"good": _renonce(good, mapping), "bad": _renonce(bad, mapping), "group": prop})
    for row in rows:
        for word in COMPS_NONCE:
            assert not re.search(rf"\b{word}\b", row["good"] + row["bad"], re.IGNORECASE)
    return rows


def build_text(podcast_csv: Path, tal_rows_dir: Path) -> dict:
    with podcast_csv.open(encoding="utf-8") as handle:
        words = [row["word"] for row in csv.DictReader(handle)]
    transcript = " ".join(w.strip() for w in words if w.strip())
    (OUT / "podcast_transcript.txt").write_text(transcript + "\n", encoding="utf-8")

    episodes = {}
    for path in sorted(tal_rows_dir.glob("rows_*.json")):
        for row in json.loads(path.read_text())["rows"]:
            episodes[row["row_idx"]] = row["row"]["text"]
    assert "monkey in the middle" in episodes[ECOG_EPISODE_ROW].lower()
    secret = []
    for idx in SECRET_TAL_ROWS:
        text = episodes[idx]
        secret.append({
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "n_chars": len(text),
        })
    return {
        "documents": ["podcast_transcript.txt"],
        "tal_secret_episodes": secret,
        "context_tokens": 50,
        "stride_tokens": 25,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blimp-dir", type=Path, required=True)
    parser.add_argument("--comps-dir", type=Path, required=True)
    parser.add_argument("--podcast-csv", type=Path, required=True)
    parser.add_argument("--tal-rows", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20251027)
    write_jsonl(OUT / "syntax_pairs.jsonl", build_syntax(args.blimp_dir, rng))
    write_jsonl(OUT / "meaning_pairs.jsonl", build_meaning(args.comps_dir, rng))
    write_jsonl(OUT / "reasoning_pairs.jsonl", build_reasoning(args.comps_dir, rng))
    manifest = build_text(args.podcast_csv, args.tal_rows)
    (OUT / "text_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
