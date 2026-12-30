"""Tests for the exploratory code. All data here is invented."""

import numpy as np
import pandas as pd
import pytest

from src.explore import compare_groups, count_and_draw, gap, neighbouring_pairs


def test_gap_by_hand():
    a = pd.Series({"effect": 5.0, "se": 3.0, "mps": 30})
    b = pd.Series({"effect": 1.0, "se": 4.0, "mps": 30})
    r = gap(a, b)
    assert r["effect"] == 4 and r["se"] == pytest.approx(5)
    assert r["low"] < 4 - 1.96 * 5 and r["low"] + r["high"] == pytest.approx(8)


def _paragraphs(rows):
    """rows: (speech, seq, language, words, quebec)"""
    d = pd.DataFrame(rows, columns=["speech_fe", "paragraph_seq", "floor_language", "n_words", "quebec_en"])
    return d.assign(parliament=44, session=1, sitting=1)


def test_pairs_must_be_neighbours_in_one_speech_and_short():
    d = _paragraphs([("a", 1, "EN", 30, 0), ("a", 2, "FR", 30, 1),      # a pair
                     ("b", 3, "EN", 30, 0),                             # other speech
                     ("b", 5, "FR", 30, 0),                             # a paragraph is missing between
                     ("b", 6, "EN", 90, 0),                             # too long
                     ("c", 7, "FR", 30, 1), ("c", 8, "EN", 30, 0)])     # a pair, French first
    p = neighbouring_pairs(d)
    assert list(p.speech_fe_EN) == ["a", "c"] and list(p["first"]) == ["EN", "FR"]
    assert list(p.paragraph_seq_EN) == [1, 8] and list(p.paragraph_seq_FR) == [2, 7]


def test_counts_cover_every_pair_and_no_mp_is_drawn_twice():
    rng = np.random.default_rng(0)
    n = 60
    p = pd.DataFrame({f"{m}_en_{s}": rng.integers(0, 2, n) for m in ("quebec", "canadians", "attack") for s in ("EN", "FR")})
    for c in ("speaker_name", "party", "province", "date", "subject_heading", "parliament", "session", "sitting",
              "intervention_id", "original_text"):
        p[c + "_EN"] = "x"
    p["original_text_FR"], p["text_en_FR"], p["first"] = "x", "x", "EN"
    p["speaker_id_EN"] = np.arange(n) % 5
    p["speaker_name_EN"] = p.speaker_id_EN
    counts, drawn = count_and_draw(p)
    assert (counts.shows_result + counts.shows_reverse + counts.same_in_both == n).all()
    assert drawn.mp.nunique() == 3
    first = counts.set_index("measure").loc["quebec"]
    assert first.shows_result == ((p.quebec_en_FR == 1) & (p.quebec_en_EN == 0)).sum()


def test_groups_recover_different_invented_effects():
    rng = np.random.default_rng(1)
    n = 12000
    mp, french = rng.integers(0, 40, n), rng.integers(0, 2, n).astype(float)
    d = pd.DataFrame({"speaker_id": mp, "french": french, "province": np.where(mp < 20, "Quebec", "Ontario"),
                      "mp_fe": mp, "heading_fe": rng.integers(0, 10, n), "order_of_business_clean": "x",
                      "session_fe": "x", "previous_language": "EN", "speech_fe": np.arange(n) // 6 * 100 + mp})
    for m in ("quebec", "canadians", "provinces", "attack"):
        y = (rng.random(n) < 0.2 + np.where(mp < 20, 0.3, 0.0) * french).astype(float)
        d[m + "_en"] = d[m + "_fr"] = y
    r = compare_groups(d).query("version == 'main' and measure == 'quebec'").set_index("group")
    assert r.effect["Quebec MPs"] == pytest.approx(30, abs=5) and abs(r.effect["Other MPs"]) < 5
    assert r.low["Gap"] > 15
