"""Minimal-pair data loaders for the residual reasoning reproduction.

The original paper uses BLiMP for syntax and COMPS for meaning/reasoning.
This module is method-agnostic: it only returns sentence pairs and labels for
probing, so both the paper method and future alternatives can use the same
problem instances.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MinimalPair:
    good: str
    bad: str
    task: str
    source: str
    group: str = ""


ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads"


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_blimp_file(path: Path, limit: int) -> list[MinimalPair]:
    pairs: list[MinimalPair] = []
    for row in _read_jsonl(path):
        if len(pairs) >= limit:
            break
        pairs.append(
            MinimalPair(
                good=row["sentence_good"],
                bad=row["sentence_bad"],
                task="syntax",
                source=f"BLiMP:{path.stem}",
                group=f"BLiMP:{path.stem}:{len(pairs)}",
            )
        )
    return pairs


def _dedupe_and_sample(pairs: list[MinimalPair], limit: int, seed: int) -> list[MinimalPair]:
    seen: set[tuple[str, str]] = set()
    unique: list[MinimalPair] = []
    for pair in pairs:
        key = (pair.good, pair.bad)
        if key not in seen:
            seen.add(key)
            unique.append(pair)
    random.Random(seed).shuffle(unique)
    return unique[:limit]


def load_syntax_pairs(limit: int = 256, seed: int = 13) -> list[MinimalPair]:
    """Load BLiMP syntax pairs, falling back to small local examples."""

    blimp_dir = DOWNLOADS / "blimp" / "data"
    preferred = [
        "regular_plural_subject_verb_agreement_1.jsonl",
        "irregular_plural_subject_verb_agreement_1.jsonl",
        "anaphor_number_agreement.jsonl",
        "determiner_noun_agreement_1.jsonl",
    ]
    pairs: list[MinimalPair] = []
    per_file = max(1, limit // len(preferred))
    if blimp_dir.exists():
        for filename in preferred:
            path = blimp_dir / filename
            if path.exists():
                pairs.extend(_read_blimp_file(path, per_file))
    if len(pairs) >= max(16, limit // 4):
        random.Random(seed).shuffle(pairs)
        return pairs[:limit]

    fallback = [
        ("The cats annoy Tim.", "The cats annoys Tim."),
        ("The child eats lunch.", "The child eat lunch."),
        ("These books are old.", "These books is old."),
        ("The pilots were ready.", "The pilots was ready."),
        ("A teacher knows herself.", "A teacher knows themselves."),
        ("The dog chased itself.", "The dog chased themselves."),
    ]
    return [
        MinimalPair(g, b, "syntax", "local_syntax", f"local_syntax:{idx}")
        for idx, (g, b) in enumerate(fallback)
    ]


def load_meaning_pairs(limit: int = 256, seed: int = 17) -> list[MinimalPair]:
    """Return COMPS-style property minimal pairs for surface meaning."""

    comps_base = DOWNLOADS / "comps" / "data" / "results" / "comps_base_gpt2_results.jsonl"
    if comps_base.exists():
        pairs: list[MinimalPair] = []
        for row in _read_jsonl(comps_base):
            good = f"{row['prefix_acceptable']} {row['property_phrase']}"
            bad = f"{row['prefix_unacceptable']} {row['property_phrase']}"
            pairs.append(
                MinimalPair(
                    good=good,
                    bad=bad,
                    task="meaning",
                    source=f"COMPS:base:{row.get('condition', 'unknown')}",
                    group=f"COMPS:property:{row['property']}",
                )
            )
        if len(pairs) >= limit:
            return _dedupe_and_sample(pairs, limit, seed)

    concepts = [
        ("oven", "refrigerator", "can heat food"),
        ("hammer", "pillow", "can drive nails"),
        ("eagle", "penguin", "can fly high"),
        ("knife", "spoon", "can slice bread"),
        ("bicycle", "sofa", "has two wheels"),
        ("violin", "ladder", "can make music"),
        ("umbrella", "candle", "can block rain"),
        ("compass", "blanket", "can show direction"),
        ("microscope", "basket", "can magnify cells"),
        ("key", "banana", "can unlock doors"),
        ("saw", "towel", "can cut wood"),
        ("thermometer", "chair", "can measure temperature"),
    ]
    rng = random.Random(seed)
    pairs: list[MinimalPair] = []
    while len(pairs) < limit:
        good, bad, prop = rng.choice(concepts)
        article_g = "An" if good[0] in "aeiou" else "A"
        article_b = "An" if bad[0] in "aeiou" else "A"
        pairs.append(
            MinimalPair(
                good=f"{article_g} {good} {prop}.",
                bad=f"{article_b} {bad} {prop}.",
                task="meaning",
                source="COMPS_style_local_base",
                group=f"local_property:{prop}",
            )
        )
    return pairs


def load_reasoning_pairs(limit: int = 256, seed: int = 19) -> list[MinimalPair]:
    """Return COMPS-WUGS-DIST-style inference pairs with distractors."""

    comps_wugs = DOWNLOADS / "comps" / "data" / "results" / "comps_wugs_dist_isa_gpt2_results.jsonl"
    if comps_wugs.exists():
        pairs: list[MinimalPair] = []
        for row in _read_jsonl(comps_wugs):
            good = f"{row['prefix_acceptable']} {row['property_phrase']}"
            bad = f"{row['prefix_unacceptable']} {row['property_phrase']}"
            pairs.append(
                MinimalPair(
                    good=good,
                    bad=bad,
                    task="reasoning",
                    source=(
                        "COMPS:wugs_dist_isa:"
                        f"{row.get('negative_sample_type', 'unknown')}:"
                        f"{row.get('distraction_type', 'unknown')}"
                    ),
                    group=f"COMPS:wugs_property:{row['property']}",
                )
            )
        if len(pairs) >= limit:
            return _dedupe_and_sample(pairs, limit, seed)

    concepts = [
        ("oven", "refrigerator", "can heat food"),
        ("hammer", "pillow", "can drive nails"),
        ("eagle", "penguin", "can fly high"),
        ("knife", "spoon", "can slice bread"),
        ("bicycle", "sofa", "has two wheels"),
        ("violin", "ladder", "can make music"),
        ("umbrella", "candle", "can block rain"),
        ("compass", "blanket", "can show direction"),
        ("microscope", "basket", "can magnify cells"),
        ("key", "banana", "can unlock doors"),
        ("saw", "towel", "can cut wood"),
        ("thermometer", "chair", "can measure temperature"),
    ]
    nonce = ["wug", "dax", "blicket", "toma", "kiki", "zup", "fep", "miv"]
    rng = random.Random(seed)
    pairs: list[MinimalPair] = []
    while len(pairs) < limit:
        good_concept, bad_concept, prop = rng.choice(concepts)
        good_word, bad_word = rng.sample(nonce, 2)
        distractor_concept = rng.choice([c[1] for c in concepts if c[1] != bad_concept])
        prefix_parts = [
            f"A {good_word} is an {good_concept}." if good_concept[0] in "aeiou" else f"A {good_word} is a {good_concept}.",
            f"A {bad_word} is an {bad_concept}." if bad_concept[0] in "aeiou" else f"A {bad_word} is a {bad_concept}.",
            f"The extra object is a {distractor_concept}.",
        ]
        rng.shuffle(prefix_parts)
        prefix = " ".join(prefix_parts)
        pairs.append(
            MinimalPair(
                good=f"{prefix} Therefore, a {good_word} {prop}.",
                bad=f"{prefix} Therefore, a {bad_word} {prop}.",
                task="reasoning",
                source="COMPS_WUGS_DIST_style_local",
                group=f"local_wugs_property:{prop}",
            )
        )
    return pairs


def load_all_tasks(limit_per_task: int = 256, seed: int = 13) -> dict[str, list[MinimalPair]]:
    return {
        "syntax": load_syntax_pairs(limit_per_task, seed),
        "meaning": load_meaning_pairs(limit_per_task, seed + 1),
        "reasoning": load_reasoning_pairs(limit_per_task, seed + 2),
    }


def load_residual_corpus(limit: int = 768, seed: int = 23) -> list[str]:
    """Corpus used to fit layer-to-layer residual ridge maps."""

    tasks = load_all_tasks(max(8, limit // 6), seed)
    sentences: list[str] = []
    for pairs in tasks.values():
        for pair in pairs:
            sentences.extend([pair.good, pair.bad])
    random.Random(seed).shuffle(sentences)
    return sentences[:limit]
