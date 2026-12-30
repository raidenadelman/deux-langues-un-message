"""EXPLORATORY comparison and examples, run after the holdout was opened. No verdicts.

Usage:  .venv/bin/python -m src.explore

1. Quebec vs non-Quebec MPs. Planned as exploratory before the test,
   but written and run after the holdout results were known. The pre-registered models are
   fitted separately to MPs with a Quebec riding and to all others. The gap between the two
   effects is tested by treating the groups as independent (no MP is in both).
2. Examples. Neighbouring paragraphs from one speech, one in each language, drawn at random
   from the pairs that SHOW each main result. How many pairs show it, show the reverse, or
   show no difference is reported too, so the examples can't pass for typical ones.

Writes outputs/explore_quebec_mps.csv and outputs/examples.csv.
The word lists, models and pre-registered results are not changed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config as C
from src.fetch import PROJECT_ROOT
from src.models import load, run

OUTPUTS = PROJECT_ROOT / "outputs"
KEEP = ["hypothesis", "measure", "version", "effect", "se", "low", "high", "mps", "n",
        "raw_rate_english", "raw_rate_french"]
# measure -> language in which the main result says it is MORE common
EXAMPLE_PATTERNS = {"quebec": "FR", "canadians": "EN", "attack": "EN"}


def gap(a: pd.Series, b: pd.Series) -> dict:
    """Effect in group a minus effect in group b, for two groups with no MP in common."""
    diff, va, vb = a.effect - b.effect, a.se ** 2, b.se ** 2
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.mps - 1) + vb ** 2 / (b.mps - 1))   # Welch
    half = stats.t.ppf(0.975, df) * se
    return {"effect": diff, "se": se, "low": diff - half, "high": diff + half}


def compare_groups(d: pd.DataFrame) -> pd.DataFrame:
    """Every pre-registered model for Quebec MPs, other MPs, and the gap between them."""
    from_quebec = d.province == "Quebec"
    assert d.province.notna().all()
    assert not set(d.speaker_id[from_quebec]) & set(d.speaker_id[~from_quebec])
    quebec, other = (run(d[g].reset_index(drop=True))[KEEP] for g in (from_quebec, ~from_quebec))
    gaps = quebec[["hypothesis", "measure", "version"]].join(
        pd.DataFrame([gap(a, b) for (_, a), (_, b) in zip(quebec.iterrows(), other.iterrows())]))
    return pd.concat([quebec.assign(group="Quebec MPs"), other.assign(group="Other MPs"),
                      gaps.assign(group="Gap")], ignore_index=True)


def neighbouring_pairs(d: pd.DataFrame) -> pd.DataFrame:
    """Consecutive short paragraphs of one speech, one in each language (columns _EN, _FR)."""
    d = d.sort_values(["parliament", "session", "sitting", "paragraph_seq"]).reset_index(drop=True)
    nxt = d.shift(-1)
    short = d.n_words.between(C.EXAMPLE_MIN_WORDS, C.EXAMPLE_MAX_WORDS)
    first = np.flatnonzero((d.speech_fe == nxt.speech_fe) & (nxt.paragraph_seq == d.paragraph_seq + 1)
                           & (d.floor_language != nxt.floor_language) & short & short.shift(-1, fill_value=False))
    second = first + 1
    english_first = (d.floor_language.to_numpy()[first] == "EN")
    en = d.iloc[np.where(english_first, first, second)].reset_index(drop=True)
    fr = d.iloc[np.where(english_first, second, first)].reset_index(drop=True)
    return en.join(fr, suffixes=("_EN", "_FR")).assign(first=np.where(english_first, "EN", "FR"))


def count_and_draw(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How often neighbouring pairs show each result, and one random example of each (no MP twice)."""
    counts, drawn, used = [], [], set()
    for m, more in EXAMPLE_PATTERNS.items():
        en, fr = pairs[f"{m}_en_EN"].astype(bool), pairs[f"{m}_en_FR"].astype(bool)
        shows, reverse = (fr & ~en, en & ~fr) if more == "FR" else (en & ~fr, fr & ~en)
        counts.append({"measure": m, "pairs": len(pairs), "shows_result": shows.sum(),
                       "shows_reverse": reverse.sum(), "same_in_both": (en == fr).sum()})
        pick = pairs[shows & ~pairs.speaker_id_EN.isin(used)].sample(1, random_state=C.EXAMPLE_SEED).iloc[0]
        used.add(pick.speaker_id_EN)
        drawn.append({"measure": m, "mp": pick.speaker_name_EN, "party": pick.party_EN, "province": pick.province_EN,
                      "date": pick.date_EN, "heading": pick.subject_heading_EN, "spoken_first": pick["first"],
                      "english_paragraph": pick.original_text_EN, "french_paragraph": pick.original_text_FR,
                      "french_translated": pick.text_en_FR,
                      "url": (f"https://www.ourcommons.ca/DocumentViewer/en/{pick.parliament_EN}-{pick.session_EN}"
                              f"/house/sitting-{pick.sitting_EN}/hansard#Int-{pick.intervention_id_EN}")})
    return pd.DataFrame(counts), pd.DataFrame(drawn)


def main() -> None:
    print("EXPLORATORY, run after the holdout was opened. No verdicts.")
    d = load(C.HOLDOUT_PARLIAMENTS, open_holdout=True)
    out = compare_groups(d)
    out.to_csv(OUTPUTS / "explore_quebec_mps.csv", index=False, float_format="%.5g")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(out.round(2).to_string(index=False))
        counts, drawn = count_and_draw(neighbouring_pairs(d))
        drawn.to_csv(OUTPUTS / "examples.csv", index=False)
        print("\nNeighbouring English/French paragraphs in one speech:\n" + counts.to_string(index=False))
    for r in drawn.to_dict("records"):
        print("\n" + "\n".join(f"{k}: {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
