"""Tests for parsing, alignment, member matching and the bilingual-MP definition.

Fixtures in tests/fixtures/ are made up (not real Hansard). They copy the
real structure and include every edge case found in the real files.
Run:  .venv/bin/python -m pytest -v
"""

from pathlib import Path

import pandas as pd
import pytest

from src.align import align_sitting
from src.build import clean_order_of_business, role_category, validate
from src.describe import BILINGUAL_MIN_WORDS, bilingual_mps
from src.members import match_speaker, parse_label
from src.parse import norm_lang, parse_sitting, parse_text_only

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def parsed():
    kept, excl, counts = parse_sitting(FIX / "mini-E.XML", 44, 1, 999)
    return kept, excl, counts


def para(kept, pid, n=0):
    """The n-th kept row with this paragraph id."""
    return kept[kept.paragraph_id == pid].iloc[n]


# --- FloorLanguage scope ----------------------------------------------------

def test_marker_before_heading_applies_to_first_speech(parsed):
    kept, _, _ = parsed
    assert para(kept, "10").floor_language == "FR"
    assert para(kept, "11").floor_language == "FR"


def test_mid_speech_switch_and_malformed_marker(parsed):
    kept, _, _ = parsed
    assert para(kept, "12").floor_language == "EN"  # marker was "EN."


def test_language_carries_over_to_next_intervention(parsed):
    kept, _, _ = parsed
    assert para(kept, "20").floor_language == "EN"


def test_marker_between_interventions(parsed):
    kept, _, _ = parsed
    assert para(kept, "30").floor_language == "FR"


@pytest.mark.parametrize("raw,expected", [("EN", "EN"), ("EN.", "EN"), ("FR", "FR"),
                                          ("Text", "Text"), (None, "unknown"), ("XX", "unknown")])
def test_norm_lang(raw, expected):
    assert norm_lang(raw) == expected


# --- Procedural lines are excluded and counted ------------------------------

def test_collective_interjection_excluded(parsed):
    kept, excl, _ = parsed
    assert "13" not in set(kept.paragraph_id)
    assert excl.set_index("paragraph_id").loc["13", "exclusion_reason"] == "collective_interjection"


def test_quote_only_paragraph_excluded(parsed):
    kept, excl, _ = parsed
    assert "15" not in set(kept.paragraph_id)
    assert excl.set_index("paragraph_id").loc["15", "exclusion_reason"] == "quote_only"


def test_quote_removed_from_text_and_counted(parsed):
    kept, _, _ = parsed
    row = para(kept, "30")
    assert "short quote" not in row.text and row.n_quote_words == 2


def test_non_speech_items_not_rows(parsed):
    kept, _, counts = parsed
    assert "1" not in set(kept.paragraph_id)          # "The House met at..."
    assert counts["heading"] == 2 and counts["division_list"] == 1
    assert counts["paratext_outside_intervention"] == 1


def test_inline_speaker_switch_and_resume(parsed):
    kept, _, _ = parsed
    resumed = para(kept, "14")
    assert resumed.speaker_label == "Hon. Ann Minister" and resumed.speaker_source == "inline"
    assert not resumed.text.startswith("Hon. Ann Minister")
    chair = para(kept, "21", 0)
    assert chair.speaker_label == "The Speaker"
    # The unlabelled paragraph after the chair's line stays with the chair (Hansard convention).
    assert para(kept, "21", 1).speaker_label == "The Speaker"


def test_intervention_level_collective_speaker_excluded(tmp_path):
    xml = (FIX / "mini-E.XML").read_text().replace("Mr. Bob Member (Testville, CPC)", "Some hon members")
    p = tmp_path / "x-E.XML"
    p.write_text(xml)
    kept, excl, _ = parse_sitting(p, 44, 1, 1)
    assert "20" not in set(kept.paragraph_id)
    assert excl.set_index("paragraph_id").loc["20", "exclusion_reason"] == "collective_interjection"


# --- Alignment ---------------------------------------------------------------

def _aligned():
    kept, excl, _ = parse_sitting(FIX / "mini-E.XML", 44, 1, 999)
    allp = pd.concat([kept.assign(_k=True), excl.assign(_k=False)])
    return align_sitting(allp, parse_text_only(FIX / "mini-F.XML"))


def test_alignment_with_missing_french_id_is_positional():
    merged, summary = _aligned()
    assert summary["method"] == "positional_missing_ids"
    assert summary["n_unmatched"] == 0 and summary["n_lang_disagree"] == 0
    row = merged[merged.paragraph_id == "11"].iloc[0]
    assert row.text_fr.startswith("Deuxième paragraphe")


def test_original_text_follows_floor_language():
    merged, _ = _aligned()
    fr_row = merged[merged.paragraph_id == "10"].iloc[0]
    en_row = merged[merged.paragraph_id == "12"].iloc[0]
    assert fr_row.original_text == fr_row.text_fr and fr_row.original_text.startswith("Premier")
    assert en_row.original_text == en_row.text_en and en_row.original_text.startswith("Third")


def test_duplicate_ids_align_by_position():
    merged, _ = _aligned()
    dup = merged[merged.paragraph_id == "21"].sort_values("paragraph_seq")
    assert list(dup.text_fr.str[:4]) == ["À l'", "Même"]


def test_mismatched_files_flag_unmatched_and_keep_rows():
    kept, excl, _ = parse_sitting(FIX / "mini-E.XML", 44, 1, 999)
    allp = pd.concat([kept, excl])
    fr = parse_text_only(FIX / "mini-F.XML").iloc[:-1]  # French file missing its last paragraph
    merged, summary = align_sitting(allp, fr)
    assert summary["method"] == "id_fallback"
    assert len(merged) == len(allp)                    # nothing dropped
    # Two unmatched: paragraph 30 (missing from the French file) and paragraph 11,
    # whose French twin has no id, so the id fallback cannot place it.
    unmatched = set(merged.loc[merged.align_method == "unmatched", "paragraph_id"])
    assert unmatched == {"11", "30"}
    assert summary["n_fr_only"] == 1


# --- Member matching ---------------------------------------------------------

def _members():
    rows = [(1, "Ann", "Minister", "Testtown"), (2, "Bob", "Member", "Testville"),
            (3, "Claire", "Député", "Ville-Test"), (4, "Dan", "Member", "Otherville")]
    df = pd.DataFrame(rows, columns=["person_id", "first_name", "last_name", "riding"])
    df["from_date"], df["to_date"] = pd.Timestamp("2021-09-20"), pd.Timestamp("2025-04-27")
    from src.members import fold
    df["full_fold"] = (df.first_name + " " + df.last_name).map(fold)
    df["last_fold"] = df.last_name.map(fold)
    df["riding_fold"] = df.riding.map(fold)
    return df


@pytest.mark.parametrize("label,expected", [
    ("Hon. Ann Minister (Minister of Tests, Lib.)", (1, "full_name")),
    ("Mrs. Claire Depute (Ville-Test, BQ)", (3, "full_name")),          # accents folded
    ("Mr. Robert Member (Testville, CPC)", (2, "riding")),              # nickname -> riding
    ("Mr. Somebody Member", (None, "ambiguous_last_name")),             # two Members: no guess
    ("The Assistant Deputy Speaker (Mrs. Carol Hughes)", (None, "presiding_officer")),
])
def test_match_speaker(label, expected):
    assert match_speaker(parse_label(label), pd.Timestamp("2023-05-12"), _members()) == expected


def test_no_match_outside_membership_dates():
    pid, _ = match_speaker(parse_label("Hon. Ann Minister"), pd.Timestamp("2026-01-01"), _members())
    assert pid is None


def test_parse_label_party_and_role():
    lab = parse_label("Hon. Ann Minister (Minister of Tests, Lib.)")
    assert lab.party == "Liberal" and lab.inside == "Minister of Tests"
    assert role_category(lab.inside) == "minister"
    assert role_category("Parliamentary Secretary to the Minister of Tests") == "parliamentary_secretary"
    assert role_category(float("nan")) is None


# --- Bilingual-MP definition ---------------------------------------------------

def _toy(words):
    """words: list of (speaker_id, parliament, floor_language, n_words)."""
    df = pd.DataFrame(words, columns=["speaker_id", "parliament", "floor_language", "n_words"])
    df["presiding"] = False
    df["date"] = "2023-01-01"
    df["speaker_name"], df["party"], df["province"], df["riding"] = "x", "p", "q", "r"
    return df


def test_bilingual_threshold_is_per_language_and_per_parliament():
    t = BILINGUAL_MIN_WORDS
    df = _toy([
        (1, 44, "EN", t), (1, 44, "FR", t),              # exactly at threshold -> bilingual
        (2, 44, "EN", t * 5), (2, 44, "FR", t - 1),      # one word short in FR -> not
        (3, 43, "FR", t), (3, 44, "EN", t),              # split across Parliaments -> not
        (4, 44, "EN", t // 2), (4, 44, "EN", t // 2), (4, 44, "FR", t),  # summed across paragraphs
        (5, 44, "Text", t * 3), (5, 44, "FR", t),        # written 'Text' does not count
    ])
    b = bilingual_mps(df).set_index(["speaker_id", "parliament"]).bilingual
    assert b[(1, 44)] and not b[(2, 44)] and not b[(3, 43)] and not b[(3, 44)]
    assert b[(4, 44)] and not b[(5, 44)]


def test_chair_paragraphs_do_not_count():
    t = BILINGUAL_MIN_WORDS
    df = _toy([(1, 44, "EN", t), (1, 44, "FR", t)])
    df.loc[1, "presiding"] = True
    assert not bilingual_mps(df).bilingual.any()


# --- Validation: no duplicate keys -------------------------------------------------

def _valid_df():
    df = pd.DataFrame({"parliament": [44, 44], "session": [1, 1], "sitting": [1, 1],
                       "paragraph_seq": [0, 1], "intervention_id": ["a", "a"],
                       "paragraph_id": ["x", "x"], "presiding": [False, False],
                       "floor_language": ["EN", "FR"], "date": pd.to_datetime(["2023-01-01"] * 2)})
    members = pd.DataFrame({"parliament": [44], "from_date": [pd.Timestamp("2021-09-20")],
                            "to_date": [pd.Timestamp("2025-04-27")]})
    return df, members


def test_validate_passes_and_reports_duplicate_paragraph_ids():
    df, members = _valid_df()
    lines = validate(df, members)
    assert "duplicate (sitting, paragraph_seq) rows: 0" in lines[0]
    assert "rows: 1" in lines[1]  # same ParaText id twice is reported, not fatal


def test_validate_rejects_duplicate_keys():
    df, members = _valid_df()
    df.loc[1, "paragraph_seq"] = 0
    with pytest.raises(AssertionError):
        validate(df, members)


@pytest.mark.parametrize("raw,expected", [
    ("Government Orders", "GOVERNMENT ORDERS"),
    ("PRIVATE MEMBERS’ BUSINESS", "PRIVATE MEMBERS' BUSINESS"),
    ("PRIVATE MEMBER'S BUSINESS", "PRIVATE MEMBERS' BUSINESS"),
    ("First Session—44th Parliament", "OPENING / SESSION HEADER"),
    ("", "(NONE)"), (None, "(NONE)"),
])
def test_clean_order_of_business(raw, expected):
    assert clean_order_of_business(raw) == expected


# --- Fixes from the full-data run ---------------------------------------------

def test_fold_handles_non_breaking_hyphen():
    from src.members import fold
    assert fold("Gabriel Ste‑Marie") == fold("Gabriel Ste-Marie") == "gabriel ste-marie"


def test_label_missing_closing_bracket():
    lab = parse_label("Hon. Pierre Poilievre (Leader of the Opposition, CPC")
    assert lab.name == "Pierre Poilievre" and lab.party == "Conservative"


@pytest.mark.parametrize("label", ["Assistant Deputy Speaker", "TThe Assistant Deputy Speaker",
                                   "Mr. Speaker", "Le Président", "Le vice-président adjoint"])
def test_chair_label_variants(label):
    assert parse_label(label).presiding


@pytest.mark.parametrize("label", ["Some. hon. members", "Soem hon. members", "An hon. members",
                                   "A hon. member", "Voices", "Some hon members"])
def test_collective_typos(label):
    from src.parse import COLLECTIVE
    assert COLLECTIVE.match(label)


def test_collective_regex_does_not_catch_mps():
    from src.parse import COLLECTIVE
    for name in ["Hon. Ann Minister", "Mr. Bob Member", "Honoré Member"]:
        assert not COLLECTIVE.match(name)


def _members_with_spans():
    df = _members()
    df["parliament"] = 44
    df["parl_start"], df["parl_end"] = df.from_date, df.to_date
    # Claire's listed term starts late (as for Tatiana Auguste in P45).
    df.loc[df.person_id == 3, "from_date"] = pd.Timestamp("2024-06-01")
    return df


def test_same_parliament_rule_accepts_matching_riding():
    m = _members_with_spans()
    lab = parse_label("Mrs. Claire Député (Ville-Test, BQ)")
    assert match_speaker(lab, pd.Timestamp("2023-05-12"), m) == (3, "full_name_same_parliament")


def test_same_parliament_rule_rejects_other_riding():
    m = _members_with_spans()
    lab = parse_label("Mrs. Claire Député (Somewhere Else, BQ)")
    assert match_speaker(lab, pd.Timestamp("2023-05-12"), m)[0] is None


def test_first_name_and_surname_tokens():
    m = _members()
    lab = parse_label("Ann Minister-Smith")   # fuller surname than the official one
    assert match_speaker(lab, pd.Timestamp("2023-05-12"), m) == (1, "first_name_and_surname_tokens")


def test_explicit_name_correction():
    from src.members import NAME_CORRECTIONS
    m = _members()
    m.loc[m.person_id == 4, ["first_name", "full_fold"]] = ["Murray", "murray rankin"]
    lab = parse_label("Mr. Murray Ranking")
    assert NAME_CORRECTIONS["murray ranking"] == "murray rankin"
    assert match_speaker(lab, pd.Timestamp("2023-05-12"), m) == (4, "full_name")


def test_speaker_table_when_member_row_starts_after_the_speech():
    """Regression: the full build crashed (IndexError) on MPs matched by the
    same-Parliament rule, because no member row covers the speech date."""
    from src.members import build_speaker_table
    m = _members_with_spans()
    m["province"], m["caucus_member_list"] = "Quebec", "Liberal"
    speakers = pd.DataFrame({"speaker_label": ["Mrs. Claire Député (Ville-Test, BQ)"],
                             "date": [pd.Timestamp("2023-05-12")]})
    row = build_speaker_table(speakers, m).iloc[0]
    assert row.person_id == 3 and row.match_method == "full_name_same_parliament"
    assert row.riding == "Ville-Test" and row.party == "Bloc Québécois"


def test_member_row_refuses_to_guess():
    from src.members import member_row
    with pytest.raises(LookupError):
        member_row(3, pd.Timestamp("2030-01-01"), _members_with_spans())


# --- Fixes from inspecting the full build ----------------------------------------

def test_honourable_is_not_the_chair():
    lab = parse_label("The Honourable Ann Minister")
    assert not lab.presiding and lab.name == "Ann Minister"
    assert parse_label("L’hon. Ann Minister (ministre, Lib.)").name == "Ann Minister"


def test_surname_rule_refuses_conflicting_first_name():
    """Regression: 'Steven McKinnon' (MacKinnon) was linked to Ron McKinnon."""
    m = _members()
    when = pd.Timestamp("2023-05-12")
    assert match_speaker(parse_label("Hon. Steven Minister"), when, m) == (None, "first_name_conflict")
    assert match_speaker(parse_label("Hon. Annie Minister"), when, m) == (1, "last_name_unique")
    assert match_speaker(parse_label("Mr. Minister"), when, m) == (1, "last_name_unique")


def _with_paragraphs(tmp_path, xml_paras):
    """mini-E with extra paragraphs inserted after paragraph 12 (spoken in English)."""
    import re as _re
    xml = (FIX / "mini-E.XML").read_text()
    xml, n = _re.subn(r'(<ParaText id="12">.*?</ParaText>)', lambda k: k.group(1) + xml_paras, xml,
                      count=1, flags=_re.S)
    assert n == 1
    p = tmp_path / "x-E.XML"
    p.write_text(xml)
    return parse_sitting(p, 44, 1, 1)


def test_third_language_until_next_literal_marker(tmp_path):
    kept, excl, counts = _with_paragraphs(
        tmp_path, '<ParaText id="a1">[Member spoke in Cree as follows:]</ParaText>'
                  '<ParaText id="a2">Tansi.</ParaText><ParaText id="a3">[Translation]</ParaText>'
                  '<ParaText id="a4">Back to French.</ParaText>')
    assert set(excl.set_index("paragraph_id").loc[["a1", "a3"], "exclusion_reason"]) == {"bracketed_note"}
    assert para(kept, "a2").third_language and not para(kept, "a4").third_language
    assert para(kept, "a4").floor_language == "FR"      # the typed marker switches the language
    assert counts["marker_literal_text"] == 1 and counts["marker_literal_contradicts_tag"] == 1


def test_marker_provenance(parsed):
    kept, _, _ = parsed
    first, second = para(kept, "10"), para(kept, "11")
    assert (first.paras_since_marker, first.ivs_since_marker) == (0, 0)
    assert (second.paras_since_marker, second.ivs_since_marker) == (1, 0)
    assert para(kept, "20").ivs_since_marker == 1       # language carried over
    assert para(kept, "30").ivs_since_marker == 0       # own marker


def test_disputed_and_third_language_rows_leave_the_analysis_population():
    from src.describe import mp_paragraphs
    df = _toy([(1, 44, "EN", 10)] * 3)
    df["third_language"], df["lang_agrees"] = [False, True, False], [True, True, False]
    assert list(mp_paragraphs(df).index) == [0]
