"""Turn a paragraph into measures. Word lists are in src/config.py.

Every measure is computed twice: on the English-file text (suffix _en) and on the
French-file text (suffix _fr). One of the two is always the original and the other
a translation. Three uses:
  * comparing speech across languages needs one common language, so content is
    compared on _en for everybody, then again on _fr as a check;
  * where the two disagree for the same paragraph, the word lists aren't
    equivalent, or the translation changed something (src/validation.py);
  * tone: translators soften, which biases _en and _fr in OPPOSITE directions.
    A tone difference is only believable if it has the same sign on both.

Measures (all yes/no except tone_rate):
  quebec, canadians, provinces, dollars, spending, number
  tone_rate   negative words + negations per 100 words;  negative = tone_rate >= threshold
  attack      names a rival party, leader or government AND has a negative word or a
              negation ("rival" depends on the speaker's own party)
"""

from __future__ import annotations

import re

import pandas as pd

from src import config as C

SIDES = {"EN": "text_en", "FR": "text_fr"}
BINARY = ["quebec", "canadians", "provinces", "attack", "dollars", "spending", "negative", "number"]
NEVER = r"(?!)"


def _compile(match: dict, drop: dict | None = None, flags: int = 0) -> dict:
    return {s: (re.compile(match[s], flags), re.compile((drop or {}).get(s, NEVER), flags)) for s in SIDES}


def lexicon_regex(words: str) -> re.Pattern:
    """'fail* bad' -> whole words, where * allows any ending."""
    parts = [w.replace("*", r"\w*") for w in words.split()]
    return re.compile(r"(?<![\w-])(?:" + "|".join(parts) + r")(?![\w-])", re.I)


SIMPLE = {
    "quebec": _compile(C.QUEBEC, C.QUEBEC_DROP),
    "canadians": _compile(C.CANADIANS, C.CANADIANS_DROP),
    "provinces": _compile(C.PROVINCES, flags=re.I),
    "dollars": _compile(C.DOLLARS, C.DOLLARS_DROP, re.I),
    "spending": _compile(C.SPENDING, C.SPENDING_DROP, re.I),
    "number": _compile(C.NUMBER, C.NUMBER_DROP),
}
NEG = {s: lexicon_regex(C.NEGATIVE[s] + " " + C.NEGATION[s]) for s in SIDES}


def normalise(text) -> str:
    """Straight apostrophes, ordinary spaces and hyphens, so one pattern fits all spellings."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("‑", "-").replace("\u00a0", " ").replace("\u202f", " "))


def has(measure: str, side: str, text: str) -> bool:
    """Does `text` match a simple measure, after removing its DROP patterns?"""
    match, drop = SIMPLE[measure][side]
    return bool(match.search(drop.sub(" ", text)))


def tone_rate(side: str, text: str) -> float:
    """Negative words and negations per 100 words."""
    n = len(text.split())
    return 100 * len(NEG[side].findall(text)) / n if n else 0.0


def rival_regex(party: str, side: str) -> re.Pattern:
    """Names of everyone who is NOT on the speaker's side."""
    parts = [w[side] for p, w in C.PARTY_WORDS.items() if p != party]
    parts.append(C.OPPOSITION_WORDS[side] if party == C.GOVERNMENT_PARTY else C.GOVERNMENT_WORDS[side])
    return re.compile("|".join(parts))


_RIVALS: dict = {}


def attack(side: str, text: str, party: str) -> bool:
    """Names a rival and contains a negative word or a negation."""
    key = (party, side)
    if key not in _RIVALS:
        _RIVALS[key] = rival_regex(party, side)
    return bool(_RIVALS[key].search(text) and NEG[side].search(text))


def measure(df: pd.DataFrame) -> pd.DataFrame:
    """All measures for a table with text_en, text_fr and party. Same index as df."""
    out = {}
    for side, col in SIDES.items():
        suffix = "_" + side.lower()
        texts = [normalise(t) for t in df[col]]
        for m in SIMPLE:
            out[m + suffix] = [has(m, side, t) for t in texts]
        rates = [tone_rate(side, t) for t in texts]
        out["tone_rate" + suffix] = rates
        out["negative" + suffix] = [r >= C.NEGATIVE_MIN_PER_100 for r in rates]
        out["attack" + suffix] = [attack(side, t, p) for t, p in zip(texts, df.party)]
    return pd.DataFrame(out, index=df.index)


def pick_original(measures: pd.DataFrame, floor_language: pd.Series, name: str) -> pd.Series:
    """The version of a measure taken from the language actually spoken."""
    return measures[name + "_en"].where(floor_language == "EN", measures[name + "_fr"])
