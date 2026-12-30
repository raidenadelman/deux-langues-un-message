"""Build data/processed/paragraphs.parquet from the raw XML.

Usage:  .venv/bin/python -m src.build

Pipeline per sitting: parse the EN file (speakers, headings, exclusions) ->
parse the FR file (text only) -> align -> keep non-excluded rows.
Then link speakers to PersonIds (src/members.py), fill party/role on the day,
validate, and write:

  data/processed/paragraphs.parquet          one row per kept speech paragraph
  data/processed/excluded_paragraphs.parquet every excluded paragraph + reason
  data/processed/sitting_log.csv             per sitting: status, counts, alignment
  data/processed/speaker_matches.csv         every distinct (label, date) and its match
  data/processed/unmatched_speakers.csv      non-chair speakers that could not be matched
"""

from __future__ import annotations

import sys

import pandas as pd

from src.align import align_sitting
from src.fetch import SESSIONS, get_sitting_calendar, sitting_xml_path, PROJECT_ROOT
from src.members import build_speaker_table, load_members, parse_label
from src.parse import parse_sitting, parse_text_only

OUT = PROJECT_ROOT / "data" / "processed"


def role_category(role: str | None) -> str | None:
    """Classify a role string from a Hansard label."""
    if not isinstance(role, str) or not role:  # missing values arrive as NaN
        return None
    r = role.lower()
    if r.startswith("prime minister"):
        return "prime_minister"
    if r.startswith("parliamentary secretary"):
        return "parliamentary_secretary"
    if "minister" in r or r.startswith(("leader of the government", "president of the treasury",
                                        "president of the queen", "president of the king")):
        return "minister"
    return "other_role"


def clean_order_of_business(title) -> str:
    """Standardise OrderOfBusinessTitle spellings seen in the data.

    e.g. 'Government Orders' / 'GOVERNMENT ORDERS' -> 'GOVERNMENT ORDERS';
    "PRIVATE MEMBERS’ BUSINESS" / "PRIVATE MEMBER'S BUSINESS" -> "PRIVATE MEMBERS' BUSINESS";
    'First Session—44th Parliament', 'Opening of Parliament' -> 'OPENING / SESSION HEADER'.
    """
    if not isinstance(title, str) or not title.strip():
        return "(NONE)"
    t = " ".join(title.replace("’", "'").upper().split())
    t = t.replace("PRIVATE MEMBER'S", "PRIVATE MEMBERS'")
    if t.startswith(("FIRST SESSION", "SECOND SESSION", "OPENING OF")):
        return "OPENING / SESSION HEADER"
    return t


def parse_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse and align every sitting in the calendars. Never drops a sitting silently."""
    kept_all, excl_all, log = [], [], []
    sittings = [(p, s, n, d) for p, s in SESSIONS for n, d in get_sitting_calendar(p, s)]
    for i, (parl, sess, num, date) in enumerate(sittings, 1):
        pe, pf = sitting_xml_path(parl, sess, num, "E"), sitting_xml_path(parl, sess, num, "F")
        entry = {"parliament": parl, "session": sess, "sitting": num, "calendar_date": date}
        if not pe.exists() or not pf.exists():
            entry["status"] = "missing_file_" + ("E" if not pe.exists() else "F")
            log.append(entry)
            continue
        try:
            kept, excl, counts = parse_sitting(pe, parl, sess, num)
            fr = parse_text_only(pf)
        except Exception as exc:  # log and continue; never silently skip
            entry["status"] = f"parse_error: {type(exc).__name__}: {exc}"[:300]
            log.append(entry)
            continue
        allp = pd.concat([kept.assign(_kept=True), excl.assign(_kept=False)], ignore_index=True)
        aligned, summary = align_sitting(allp, fr)
        kept_all.append(aligned[aligned._kept].drop(columns=["_kept", "exclusion_reason"], errors="ignore"))
        excl_all.append(aligned[~aligned._kept].drop(columns="_kept"))
        entry.update(status="ok", xml_date=kept.date.iloc[0] if len(kept) else None,
                     n_kept=len(kept), n_excluded=len(excl), **dict(counts),
                     **{f"align_{k}": v for k, v in summary.items()})
        log.append(entry)
        if i % 100 == 0:
            print(f"  parsed {i}/{len(sittings)}", flush=True)
    return (pd.concat(kept_all, ignore_index=True), pd.concat(excl_all, ignore_index=True),
            pd.DataFrame(log))


def attach_members(df: pd.DataFrame, members: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add person_id, party, riding, province and role to each paragraph."""
    df = df.assign(date=pd.to_datetime(df.date))
    table = build_speaker_table(df[["speaker_label", "date"]], members)
    df = df.merge(table, on=["speaker_label", "date"], how="left")

    # Role from the label (only interventions carry the affiliation Type).
    labels = df.speaker_label.map(parse_label)
    inside = labels.map(lambda l: l.inside)
    is_role_type = df.affiliation_type.isin(["1", "4", "96", "18"])
    df["role_label"] = inside.where(is_role_type)

    # Fill party and role per person per day from any bracketed label that day.
    day = df[df.person_id.notna()].groupby(["person_id", "date"])
    party_day = day.party_label.agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None)
    role_day = day.role_label.agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None)
    df = df.merge(party_day.rename("party_day").reset_index(), on=["person_id", "date"], how="left")
    df = df.merge(role_day.rename("role").reset_index(), on=["person_id", "date"], how="left")
    df["party"] = df.party_label.fillna(df.party_day).fillna(df.party_member_list)
    df["party_source"] = "member_list"
    df.loc[df.party_day.notna(), "party_source"] = "hansard_label_same_day"
    df.loc[df.party_label.notna(), "party_source"] = "hansard_label"
    df.loc[df.party.isna(), "party_source"] = "none"
    df["role_category"] = df.role.map(role_category)
    df = df.drop(columns=["party_day", "role_label"])
    return df, table


def validate(df: pd.DataFrame, members: pd.DataFrame) -> list[str]:
    """Validation checks. Returns printable lines; raises on a hard failure."""
    lines = []
    dup = df.duplicated(["parliament", "session", "sitting", "paragraph_seq"]).sum()
    lines.append(f"duplicate (sitting, paragraph_seq) rows: {dup}")
    dup_id = df.duplicated(["parliament", "session", "sitting", "intervention_id", "paragraph_id"]).sum()
    lines.append(f"duplicate (sitting, intervention_id, paragraph_id) rows: {dup_id} "
                 "(known: ParaText ids are not unique; key is paragraph_seq)")
    if dup:
        raise AssertionError("duplicate keys")

    mp = df[~df.presiding.fillna(False)]
    has_lang = mp.floor_language.isin(["EN", "FR"]).mean()
    lines.append(f"MP (non-chair) paragraphs with floor_language EN/FR: {has_lang:.4%} "
                 f"(Text: {(mp.floor_language == 'Text').sum()}, unknown: {(mp.floor_language == 'unknown').sum()})")

    spans = members.groupby("parliament").agg(start=("from_date", "min"), end=("to_date", "max"))
    d = df.merge(spans, left_on="parliament", right_index=True)
    outside = d[(d.date < d.start) | (d.date > d.end)]
    lines.append(f"paragraphs dated outside their Parliament's span (from member list): {len(outside)}")
    for parl, row in spans.iterrows():
        sub = df[df.parliament == parl]
        lines.append(f"  P{parl}: span {row.start.date()}..{row.end.date()}; "
                     f"sittings dated {sub.date.min().date()}..{sub.date.max().date()}")
    return lines


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Parsing and aligning...")
    kept, excl, log = parse_all()
    log.to_csv(OUT / "sitting_log.csv", index=False)
    print("Sitting status:", log.status.value_counts().to_dict())

    # Date check: XML date vs calendar date.
    ok = log[log.status == "ok"]
    mism = ok[ok.xml_date != ok.calendar_date]
    print(f"XML date != calendar date: {len(mism)} sittings")

    members = load_members()
    df, table = attach_members(kept, members)
    table.to_csv(OUT / "speaker_matches.csv", index=False)
    unmatched = table[(~table.presiding) & table.person_id.isna()]
    unmatched.to_csv(OUT / "unmatched_speakers.csv", index=False)

    # Word counts: original-language words (what was actually said).
    df["n_words_en"] = df.n_words
    df["n_words"] = df.original_text.fillna("").str.split().str.len()
    df["n_words"] = df.n_words.where(df.original_text.notna(), df.n_words_en)

    df["order_of_business_clean"] = df.order_of_business.map(clean_order_of_business)

    df = df.rename(columns={"person_id": "speaker_id"})
    df["speaker_id"] = df.speaker_id.astype("Int64")
    excl.to_parquet(OUT / "excluded_paragraphs.parquet", index=False)
    df.to_parquet(OUT / "paragraphs.parquet", index=False)

    print("\nVALIDATION")
    for line in validate(df.rename(columns={"speaker_id": "person_id"}), members):
        print(" ", line)

    print("\nCOUNTS")
    print(f"  sittings parsed: {len(ok)} of {len(log)}")
    print(f"  kept paragraphs: {len(df):,}   excluded: {len(excl):,}")
    print("  exclusions by reason:", excl.exclusion_reason.value_counts().to_dict())
    nonpara = [c for c in ("heading", "division_list", "procedural_text", "paratext_outside_intervention") if c in log]
    print("  non-paragraph items skipped:", {c: int(log[c].fillna(0).sum()) for c in nonpara})
    print("  alignment methods (paragraphs):", df.align_method.value_counts().to_dict())
    print("  sittings by alignment method:", ok.align_method.value_counts().to_dict())
    print("  language disagreements EN vs FR file:", int((df.lang_agrees == False).sum()))  # noqa: E712
    print("  language markers:", {c: int(log[c].fillna(0).sum()) for c in log if c.startswith("marker_")})
    mp = df[~df.presiding.fillna(False)]
    # One reason per MP paragraph, first match wins, so the rows add up.
    why = pd.Series("in analysis population", index=mp.index)
    why[mp.lang_agrees.eq(False)] = "EN and FR files disagree on language"
    why[mp.third_language] = "third language"
    why[~mp.floor_language.isin(["EN", "FR"])] = "floor_language Text/unknown"
    why[mp.speaker_id.isna()] = "speaker not linked to an MP"
    print("  MP paragraphs by analysis status:", why.value_counts().to_dict())
    print(f"  chair paragraphs: {df.presiding.fillna(False).sum():,}   MP paragraphs: {len(mp):,}")
    print(f"  MP paragraphs linked to a PersonId: {mp.speaker_id.notna().mean():.4%}")
    print(f"  distinct non-chair (label, date) speakers: {(~table.presiding).sum():,}; unmatched: {len(unmatched)}")
    print("  match methods:", table[~table.presiding].match_method.value_counts().to_dict())
    print("  party source (MP paragraphs):", mp.party_source.value_counts().to_dict())
    print("  floor_language (MP paragraphs):", mp.floor_language.value_counts().to_dict())
    print("  paragraphs by Parliament:", df.groupby("parliament").size().to_dict())


if __name__ == "__main__":
    sys.exit(main())
