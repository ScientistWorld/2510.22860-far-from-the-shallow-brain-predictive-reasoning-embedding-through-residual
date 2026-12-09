"""Visible data loaders for the residual-disentanglement benchmark.

Method-agnostic: returns probing minimal pairs and natural-text documents from
the visible downloads (``scripts/download.sh``). Nothing here is used by the
hidden test, which keeps its own inputs under ``eval/test/``.

* Syntax probes: BLiMP agreement paradigms (Warstadt et al., 2020).
* Meaning probes: COMPS-BASE property-knowledge pairs (Misra et al., 2023).
* Reasoning probes: COMPS-WUGS-DIST property-inheritance pairs with distractors.
* Natural text: This American Life podcast transcripts (one document per
  episode). Rows ``DEV_ROWS`` are reserved for the visible train evaluator; the
  rest form the ``fit`` split.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads"

SYNTAX_PARADIGMS = [
    "regular_plural_subject_verb_agreement_1",
    "irregular_plural_subject_verb_agreement_1",
    "anaphor_number_agreement",
    "determiner_noun_agreement_1",
    "determiner_noun_agreement_irregular_1",
    "determiner_noun_agreement_with_adjective_1",
]
DEV_ROWS = (0, 1, 2)


@dataclass(frozen=True)
class MinimalPair:
    good: str
    bad: str
    task: str
    source: str
    group: str = ""


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/download.sh first")
    return path


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def load_syntax_pairs(limit: int = 1000, seed: int = 13) -> list[MinimalPair]:
    """BLiMP agreement pairs, balanced across ``SYNTAX_PARADIGMS``."""

    rng = random.Random(seed)
    per = max(1, limit // len(SYNTAX_PARADIGMS))
    pairs: list[MinimalPair] = []
    for name in SYNTAX_PARADIGMS:
        rows = list(_read_jsonl(_require(DOWNLOADS / "blimp_visible" / f"{name}.jsonl")))
        rng.shuffle(rows)
        for row in rows[:per]:
            pairs.append(
                MinimalPair(
                    good=row["sentence_good"],
                    bad=row["sentence_bad"],
                    task="syntax",
                    source=f"BLiMP:{name}",
                    group=f"BLiMP:{name}:{row['pairID']}",
                )
            )
    rng.shuffle(pairs)
    return pairs[:limit]


def _load_comps(filename: str, task: str, limit: int, seed: int) -> list[MinimalPair]:
    seen: set[tuple[str, str]] = set()
    pairs: list[MinimalPair] = []
    for row in _read_jsonl(_require(DOWNLOADS / "comps_visible" / filename)):
        good = _capitalize(f"{row['prefix_acceptable']} {row['property_phrase']}")
        bad = _capitalize(f"{row['prefix_unacceptable']} {row['property_phrase']}")
        if (good, bad) in seen:
            continue
        seen.add((good, bad))
        pairs.append(
            MinimalPair(
                good=good,
                bad=bad,
                task=task,
                source=f"COMPS:{filename}:{row.get('negative_sample_type', 'unknown')}",
                group=f"COMPS:{row['property']}",
            )
        )
    random.Random(seed).shuffle(pairs)
    return pairs[:limit]


def load_meaning_pairs(limit: int = 1000, seed: int = 14) -> list[MinimalPair]:
    """COMPS-BASE: which concept has the property (grouped by property)."""

    return _load_comps("comps_base.jsonl", "meaning", limit, seed)


def load_reasoning_pairs(limit: int = 1000, seed: int = 15) -> list[MinimalPair]:
    """COMPS-WUGS-DIST: property inheritance through nonce words with distractors."""

    return _load_comps("comps_wugs_dist.jsonl", "reasoning", limit, seed)


def load_all_tasks(limit_per_task: int = 1000, seed: int = 13) -> dict[str, list[MinimalPair]]:
    return {
        "syntax": load_syntax_pairs(limit_per_task, seed),
        "meaning": load_meaning_pairs(limit_per_task, seed + 1),
        "reasoning": load_reasoning_pairs(limit_per_task, seed + 2),
    }


def load_tal_documents(split: str = "fit") -> list[tuple[int, str]]:
    """This American Life episodes as ``(row_idx, text)`` in row order.

    ``split="fit"`` returns every visible episode except ``DEV_ROWS``;
    ``split="dev"`` returns only ``DEV_ROWS``.
    """

    if split not in {"fit", "dev"}:
        raise ValueError(f"unknown split {split!r}")
    docs = []
    for row in _read_jsonl(_require(DOWNLOADS / "tal" / "episodes.jsonl")):
        is_dev = int(row["row_idx"]) in DEV_ROWS
        if (split == "dev") == is_dev:
            docs.append((int(row["row_idx"]), row["text"]))
    docs.sort()
    return docs


def load_sentence_corpus(limit: int = 2048, seed: int = 23) -> list[str]:
    """Probe sentences pooled across tasks (a small, non-natural corpus)."""

    tasks = load_all_tasks(max(8, limit // 6), seed)
    sentences: list[str] = []
    for pairs in tasks.values():
        for pair in pairs:
            sentences.extend([pair.good, pair.bad])
    random.Random(seed).shuffle(sentences)
    return sentences[:limit]
