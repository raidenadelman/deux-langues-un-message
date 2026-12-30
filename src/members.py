"""Link Hansard speakers to stable, person-level MP ids.

Why: the Hansard speaker id (Affiliation/@DbId) changes between Parliaments
and after role changes, so it cannot be used for
MP fixed effects. The House of Commons member list gives a PersonId that is
stable across Parliaments.

Sources (both published by the House of Commons):
  * Member lists: https://www.ourcommons.ca/Members/en/search/XML?parliament=N
    -> PersonId, name, riding, province, caucus, membership dates.
    One row per person per Parliament, with ONE caucus (so party switches
    inside a Parliament are not visible there).
  * The Hansard speaker label itself, e.g.
    "Mr. Gérard Deltell (Louis-Saint-Laurent, CPC)" or
    "Hon. Mélanie Joly (Minister of Canadian Heritage, Lib.)"
    -> party *on that day* and, for ministers / parliamentary secretaries,
       the role on that day.

Matching rule (no guessing): a speaker is matched only if exactly one member
sitting on that date fits. Steps, in order:
  1. full name (normalised, plus three listed misspelling corrections) + date
  2. full name + same Parliament, if unique and the riding agrees (for earlier
     terms that the member list omits)
  3. first name + every token of the official surname + date
  4. riding from the label + date
  5. last name + date, only if a single sitting member has that last name and any
     printed first name has the same initial
Anything else stays unmatched and is listed, with the reason.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from lxml import etree

from src.fetch import RAW_DIR, download_cached

PARLIAMENTS = (42, 43, 44, 45)
MEMBERS_URL = (
    "https://www.ourcommons.ca/Members/en/search/XML"
    "?parliament={parl}&caucusId=all&province=all&gender=all"
)

# Labels that denote the chair rather than an MP speaking for themselves.
PRESIDING_LABELS = {
    "the speaker", "the deputy speaker", "the assistant deputy speaker",
    "the acting speaker", "the chair", "the presiding officer",
    "the chair of committees of the whole", "the clerk of the house",
}
HONORIFICS = (r"^(le tr[eè]s hon\.|l['’]hon\.|the right honourable|the honourable|right hon\.|hon\.|hopn\."
              r"|mr\.|mrs\.|ms\.|miss|dr\.|m\.|mme)\s+")
# Chair labels that do not start with "The " (typos, French labels in the EN file).
PRESIDING_PREFIXES = ("tthe ", "assistant deputy speaker", "deputy speaker", "mr. speaker",
                      "madam speaker", "le president", "la presidente", "le vice-president",
                      "la vice-presidente")

# Explicit corrections for misspellings printed in Hansard, checked
# against the member list (same riding/period). No fuzzy matching is used.
NAME_CORRECTIONS = {
    "murray ranking": "murray rankin",   # 42-1, 2017-05-10; NDP, Victoria
    "brian may": "bryan may",            # 43-2, 2021-06-21; Lib., Cambridge
    "peter julien": "peter julian",      # NDP, New Westminster—Burnaby
    # 44-1, 2024-06-07; Lib., Gatineau (minister). Without this line the surname rule
    # picked the wrong person (Ron McKinnon).
    "steven mckinnon": "steven mackinnon",
    "william blair": "bill blair",       # 42-1, 2015-12-11; Lib., Scarborough Southwest
}

# Party abbreviations as printed in Hansard labels -> one party name.
PARTY_ABBREV = {
    "lib.": "Liberal", "cpc": "Conservative", "ndp": "NDP", "bq": "Bloc Québécois",
    "gp": "Green", "green": "Green", "ind.": "Independent", "pcc": "Conservative",
    "ppc": "People's Party", "ccf": "CCF", "ind. cons.": "Independent",
}
# Member-list caucus names -> the same vocabulary.
CAUCUS_NAMES = {
    "Liberal": "Liberal", "Conservative": "Conservative", "NDP": "NDP",
    "Bloc Québécois": "Bloc Québécois", "Green Party": "Green",
    "Independent": "Independent", "People's Party": "People's Party",
    "Independent Conservative": "Independent", "Conservative Independent": "Independent",
    "Co-operative Commonwealth Federation": "CCF",
}


def fold(text: str) -> str:
    """Lower-case, strip accents and punctuation variants, collapse spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    # Every dash/hyphen variant -> "-". Must run AFTER NFKD, which turns the
    # non-breaking hyphen U+2011 into U+2010 (this broke "Ste‑Marie" matches).
    text = re.sub(r"[‐-―−]", "-", text.replace("’", "'"))
    return " ".join(text.lower().split())


@dataclass
class Label:
    """A parsed Hansard speaker label."""
    raw: str
    name: str            # name without honorific, original spelling
    inside: str | None   # text in brackets before the party (riding OR role)
    party: str | None    # party name normalised from the abbreviation, if printed
    presiding: bool


def parse_label(raw: str) -> Label:
    """Split 'Hon. X Y (Riding or Role, Party)' into its parts."""
    text = " ".join(raw.split())
    # Chair occupants appear as "The Speaker" or "The Assistant Deputy Speaker
    # (Mrs. Carol Hughes)". Any other label starting with "The " is the chair.
    if (fold(text) in PRESIDING_LABELS
            or (fold(text).startswith("the ")
                # 45-1 prints two ministers as "The Honourable Joël Lightbound".
                and not fold(text).startswith(("the honourable ", "the right honourable ")))
            or fold(text).startswith(PRESIDING_PREFIXES)):
        return Label(text, text, None, None, True)
    # The closing bracket is sometimes missing: "Hon. X (Leader of the Opposition, CPC"
    m = re.match(r"^(.*?)\s*\((.*?)\)?\s*$", text)
    name_part, inside, party = text, None, None
    if m:
        name_part, bracket = m.group(1), m.group(2)
        head, _, tail = bracket.rpartition(",")
        if fold(tail.strip()) in PARTY_ABBREV:
            party = PARTY_ABBREV[fold(tail.strip())]
            inside = head.strip() or None
        else:
            inside = bracket.strip()
    name = re.sub(HONORIFICS, "", name_part.strip(), flags=re.I)
    return Label(text, name.strip(), inside, party, False)


def load_members(parliaments=PARLIAMENTS) -> pd.DataFrame:
    """Download (once, cached) and combine the official member lists."""
    rows = []
    for parl in parliaments:
        path = RAW_DIR / "members" / f"members_{parl}.xml"
        _, status = download_cached(MEMBERS_URL.format(parl=parl), path)
        if not path.exists():
            raise RuntimeError(f"member list for Parliament {parl} unavailable: {status}")
        for m in etree.parse(str(path)).getroot():
            first = m.findtext("PersonOfficialFirstName") or ""
            last = m.findtext("PersonOfficialLastName") or ""
            rows.append({
                "parliament": parl,
                "person_id": int(m.findtext("PersonId")),
                "first_name": first,
                "last_name": last,
                "riding": m.findtext("ConstituencyName"),
                "province": m.findtext("ConstituencyProvinceTerritoryName"),
                "caucus_member_list": CAUCUS_NAMES.get(m.findtext("CaucusShortName"),
                                                       m.findtext("CaucusShortName")),
                "from_date": pd.Timestamp(m.findtext("FromDateTime")[:10]),
                "to_date": pd.Timestamp((m.findtext("ToDateTime") or "2100-01-01")[:10]),
            })
    df = pd.DataFrame(rows)
    df["full_fold"] = (df.first_name + " " + df.last_name).map(fold)
    df["last_fold"] = df.last_name.map(fold)
    df["riding_fold"] = df.riding.map(fold)
    # Span of each Parliament (earliest start, latest end in its list), used by the
    # same-Parliament rule in match_speaker.
    span = df.groupby("parliament").agg(parl_start=("from_date", "min"), parl_end=("to_date", "max"))
    return df.merge(span, left_on="parliament", right_index=True)


def affiliation_role_like(inside: str) -> bool:
    """True if the bracket text is a role (e.g. 'Minister of ...') rather than a riding."""
    r = fold(inside)
    return any(k in r for k in ("minister", "secretary", "leader", "president", "whip", "speaker"))


def match_speaker(label: Label, date: pd.Timestamp, members: pd.DataFrame) -> tuple[int | None, str]:
    """Return (person_id, method) or (None, reason). See module docstring."""
    if label.presiding:
        return None, "presiding_officer"
    if not label.name.strip():
        return None, "empty_label"
    sitting = members[(members.from_date <= date) & (members.to_date >= date)]
    name = fold(label.name)
    name = NAME_CORRECTIONS.get(name, name)

    hits = sitting[sitting.full_fold == name]
    if hits.person_id.nunique() == 1:
        return int(hits.person_id.iloc[0]), "full_name"

    # The member list keeps ONE row per person per Parliament, so an earlier term
    # in the same Parliament can be missing (e.g. Tatiana Auguste, Terrebonne,
    # sat May 2025–Feb 2026; her official record starts 2026-04-13). Accept an exact
    # full-name match within the same Parliament only if unique and, when the label
    # names a riding, the riding agrees.
    if "parl_start" in members:
        same_parl = members[(members.parl_start <= date) & (members.parl_end >= date)
                            & (members.full_fold == name)]
        if same_parl.person_id.nunique() == 1 and (
                label.inside is None or fold(label.inside) == same_parl.riding_fold.iloc[0]
                or affiliation_role_like(label.inside)):
            return int(same_parl.person_id.iloc[0]), "full_name_same_parliament"

    if sitting.empty:
        return None, "no_member_sitting_on_date"

    # First name + every token of the official surname present in the label
    # ("Emma Harrison Hill" -> Emma Harrison; "Jessica Fancy-Landry" -> Jessica Fancy).
    tokens = set(re.split(r"[\s-]+", name))
    first = name.split()[0] if name else ""
    cand = sitting[(sitting.full_fold.str.split().str[0] == first)
                   & sitting.last_fold.map(lambda ln: set(re.split(r"[\s-]+", ln)) <= tokens)]
    if cand.person_id.nunique() == 1:
        return int(cand.person_id.iloc[0]), "first_name_and_surname_tokens"

    if label.inside:
        hits = sitting[sitting.riding_fold == fold(label.inside)]
        if hits.person_id.nunique() == 1:
            return int(hits.person_id.iloc[0]), "riding"

    last = name.split()[-1] if name else ""
    hits = sitting[sitting.last_fold == last]
    # Also allow compound last names, e.g. "Martinez Ferrada".
    if hits.empty:
        hits = sitting[sitting.last_fold.map(lambda ln: name.endswith(" " + ln))]
    if hits.person_id.nunique() == 1:
        # A printed first name must at least share its initial ("Pam" / "Pamela");
        # otherwise a misspelled surname could silently pick another MP.
        if len(name.split()) > len(hits.last_fold.iloc[0].split()) and name[0] != hits.full_fold.iloc[0][0]:
            return None, "first_name_conflict"
        return int(hits.person_id.iloc[0]), "last_name_unique"
    if hits.person_id.nunique() > 1:
        return None, "ambiguous_last_name"
    return None, "no_member_sitting_with_this_name"


def member_row(pid: int, date: pd.Timestamp, members: pd.DataFrame) -> pd.Series:
    """The member-list row that describes person `pid` on `date`.

    Normally the row whose membership dates contain `date`. A person matched by the
    same-Parliament rule has NO such row (their earlier term is missing from the
    list), so fall back to their row for the Parliament that contains `date`.
    Raises LookupError rather than guessing if neither exists.
    """
    person = members[members.person_id == pid]
    hit = person[(person.from_date <= date) & (person.to_date >= date)]
    if hit.empty and "parl_start" in person:
        hit = person[(person.parl_start <= date) & (person.parl_end >= date)]
    if hit.empty:
        raise LookupError(f"person {pid} matched on {date.date()} but has no member-list row")
    return hit.iloc[0]


def build_speaker_table(speakers: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Match each distinct (label, date) once and attach member attributes.

    `speakers` needs columns: speaker_label, date (Timestamp). Returns one row per
    distinct (speaker_label, date) with person_id, match_method, party (label
    first, member list as fallback), party_source, riding, province, role.
    """
    uniq = speakers[["speaker_label", "date"]].drop_duplicates().reset_index(drop=True)
    out = []
    for lab_raw, date in uniq.itertuples(index=False):
        lab = parse_label(lab_raw)
        pid, method = match_speaker(lab, date, members)
        row = {"speaker_label": lab_raw, "date": date, "speaker_name": lab.name,
               "person_id": pid, "match_method": method, "presiding": lab.presiding,
               "party_label": lab.party}
        if pid is not None:
            m = member_row(pid, date, members)
            row.update(riding=m.riding, province=m.province,
                       party_member_list=m.caucus_member_list)
        out.append(row)
    df = pd.DataFrame(out)
    for col in ("riding", "province", "party_member_list"):
        if col not in df:
            df[col] = None
    # Party on the day: the Hansard label if printed, else the member list.
    df["party"] = df.party_label.fillna(df.party_member_list)
    df["party_source"] = df.party_label.notna().map({True: "hansard_label", False: "member_list"})
    df.loc[df.party.isna(), "party_source"] = "none"
    return df


def role_from_label(label: Label, affiliation_type: str | None) -> str | None:
    """Ministerial role on the day, from the label (Type 4/96 = minister, 18 = PS)."""
    if affiliation_type in {"4", "96", "18", "1"} and label.inside:
        return label.inside
    return None
