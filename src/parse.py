"""Parse one Hansard sitting XML into one row per speech paragraph.

Design decisions:
  * A speech paragraph is a <ParaText> that is a direct child of an
    <Intervention>'s <Content>. Everything else (headings, division lists,
    procedural text, written answers, the opening "The House met at...") is
    not a speech paragraph and is counted, not kept.
  * floor_language: the most recent <FloorLanguage> marker before the paragraph
    in document order (EN / FR / Text; "unknown" if none yet). Malformed values
    such as "EN." are normalised.
  * Speaker: the Intervention's PersonSpeaking label, unless the paragraph starts
    with an inline bold label ("<B>Mr. Mark Gerretsen:</B> ..."). An inline label
    switches the speaker for that paragraph and the following ones in the same
    intervention until the next label.
  * Excluded (with a reason, kept in a separate log):
      collective_interjection           "Some hon. members: Oh, oh!", "An hon. member: ..."
      follows_collective_interjection   unlabelled paragraph right after one (speaker ambiguous)
      quote_only                        the whole paragraph is quoted material
      empty_text                        no text at all
      bracketed_note                    only an editorial note: "[Members sang the national anthem]"
  * third_language: True from a note such as "[Member spoke in Cree]" until the next
    language marker or the end of the intervention. floor_language only knows EN/FR,
    so these paragraphs must not be analysed as English or French.
  * Marker provenance, used by src/langcheck.py: paras_since_marker (0 = first
    paragraph after a marker) and ivs_since_marker (0 = the marker applies directly
    to this intervention, >0 = carried over from an earlier one).
  * Quoted material (<Quote>, <LegislationQuote>, <CommitteeQuote>) is removed
    from `text` and its length is stored in n_quote_words.
  * paragraph_seq: position of the paragraph among all speech paragraphs in the
    sitting (before exclusions). Used to align the EN and FR files, because
    ParaText ids are not unique.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from lxml import etree

QUOTE_TAGS = {"Quote", "LegislationQuote", "CommitteeQuote"}
# Collective interjections, including spelling variants seen in 42-1 and 43-2
# ("Some hon members", "Hon. members").
COLLECTIVE = re.compile(
    r"^(some hon\.? members?|an\.? hon\.? member|hon\.? members|des voix|une voix|voices"
    # typo variants seen in the full data: "Some. hon. members", "Soem hon. members",
    # "Som/Son hon. members", "A hon. member", "An hon. members"
    r"|\S{1,5}\.?\s+hon\.?\s+members?)\b", re.I)
VALID_LANGS = {"EN", "FR", "TEXT"}

# Language markers typed as ordinary text instead of a <FloorLanguage> element
# (349 in the full data, mostly after a passage in a third language). In the EN
# file "[Translation]" means the original was French; in the FR file "[Traduction]"
# means it was English.
LITERAL_MARKERS = {
    "E": {"[english]": "EN", "[translation]": "FR", "[french]": "FR"},
    "F": {"[français]": "FR", "[traduction]": "EN", "[anglais]": "EN"},
}
NOTE_ONLY = re.compile(r"^\[[^\]]*\]\.?$")
# English-file notes saying that a third language was spoken.
THIRD_LANGUAGE = re.compile(r"\[[^\]]*(?:spoke in|spoke [A-Z]|speaks in|speaking in|text interpreted|"
                            r"following (?:translation|text))[^\]]*\]")


def norm_lang(value: str | None) -> str:
    """Normalise a FloorLanguage attribute: 'EN.' -> 'EN', 'Text' -> 'Text'."""
    v = re.sub(r"[^A-Za-z]", "", value or "").upper()
    if v not in VALID_LANGS:
        return "unknown"
    return "Text" if v == "TEXT" else v


def clean(text: str) -> str:
    """Collapse whitespace."""
    return " ".join(text.split())


def sitting_date(root) -> str:
    """'YYYY-MM-DD' from the ExtractedInformation block."""
    get = lambda k: root.findtext(f".//ExtractedItem[@Name='{k}']")
    return f"{get('MetaDateNumYear')}-{get('MetaDateNumMonth')}-{get('MetaDateNumDay')}"


def inline_label(para) -> tuple[str | None, object | None]:
    """If the paragraph starts with a bold speaker label, return (label, element)."""
    if (para.text or "").strip() or len(para) == 0:
        return None, None
    first = para[0]
    if first.tag != "B":
        return None, None
    label = clean("".join(first.itertext())).rstrip(":").strip()
    # A label is followed by a colon, inside the <B> or right after it.
    has_colon = "".join(first.itertext()).strip().endswith(":") or (first.tail or "").lstrip().startswith(":")
    if not label or not (has_colon or COLLECTIVE.match(label)):
        return None, None
    return label, first


def paragraph_text(para, label_el) -> tuple[str, int]:
    """Text of a paragraph without the inline label and quoted material.

    Returns (text, n_quote_words).
    """
    parts, quote_words = [], 0

    def walk(el):
        nonlocal quote_words
        if el is not para:
            if el is label_el:
                parts.append((el.tail or "").lstrip().lstrip(":"))
                return
            if el.tag in QUOTE_TAGS:
                quote_words += len("".join(el.itertext()).split())
                parts.append(el.tail or "")
                return
            parts.append(el.text or "")
        else:
            parts.append(el.text or "")
        for child in el:
            walk(child)
        if el is not para:
            parts.append(el.tail or "")

    walk(para)
    return clean("".join(parts)), quote_words


def _title(el, tag) -> str | None:
    """Text of the first `tag` child of el, or None."""
    t = el.find(tag)
    return clean("".join(t.itertext())) if t is not None else None


def parse_sitting(path: Path, parliament: int, session: int, sitting: int):
    """Parse one sitting file.

    Returns (kept: DataFrame, excluded: DataFrame, counts: Counter). `counts`
    holds the number of non-paragraph items skipped (headings, divisions, ...).
    """
    root = etree.parse(str(path)).getroot()
    date = sitting_date(root)
    rows, counts = [], Counter()
    lang, timestamp = "unknown", None
    seq = 0
    paras_since, ivs_since, third = 0, 0, False
    # Per-intervention speaker state.
    cur_iv, cur_speaker, cur_source, prev_collective, in_iv_order = None, None, None, False, 0

    for el in root.iter():
        tag = el.tag
        if not isinstance(tag, str):
            continue
        if tag == "FloorLanguage":
            new = norm_lang(el.get("language"))
            counts["marker_total"] += 1
            counts["marker_repeats_current_language"] += int(new == lang)
            lang, paras_since, ivs_since, third = new, 0, 0, False
        elif tag == "Timestamp":
            timestamp = f"{int(el.get('Hr', 0)):02d}:{int(el.get('Mn', 0)):02d}"
        elif tag in ("SubjectOfBusinessTitle", "OrderOfBusinessTitle"):
            counts["heading"] += 1
        elif tag == "Division":
            counts["division_list"] += 1
        elif tag == "ProceduralText":
            counts["procedural_text"] += 1
        elif tag == "ParaText":
            parent = el.getparent()
            iv = parent.getparent() if parent is not None else None
            if parent is None or parent.tag != "Content" or iv is None or iv.tag != "Intervention":
                # Intro lines, written answers, text inside divisions, etc.
                counts["paratext_outside_intervention"] += 1
                continue

            if iv is not cur_iv:  # new intervention: reset speaker state
                aff = iv.find("PersonSpeaking/Affiliation")
                cur_iv, third = iv, False
                ivs_since += int(paras_since > 0)
                cur_speaker = clean("".join(aff.itertext())) if aff is not None else ""
                cur_source, in_iv_order = "intervention", 0
                # An intervention whose speaker is collective is itself an interjection.
                prev_collective = bool(COLLECTIVE.match(cur_speaker))
                cur_dbid = aff.get("DbId") if aff is not None else None
                cur_type = aff.get("Type") if aff is not None else None
                sob = next(iv.iterancestors("SubjectOfBusiness"), None)
                oob = next(iv.iterancestors("OrderOfBusiness"), None)
                subject = _title(sob, "SubjectOfBusinessTitle") if sob is not None else None
                oob_title = _title(oob, "OrderOfBusinessTitle") if oob is not None else None
                oob_rubric = oob.get("Rubric") if oob is not None else None

            label, label_el = inline_label(el)
            reason = None
            if label is not None:
                if COLLECTIVE.match(label):
                    reason, prev_collective = "collective_interjection", True
                else:
                    cur_speaker, cur_source, prev_collective = label, "inline", False
            elif prev_collective:
                reason = ("collective_interjection" if COLLECTIVE.match(cur_speaker or "")
                          else "follows_collective_interjection")

            text, quote_words = paragraph_text(el, label_el)
            if reason is None and not text:
                reason = "quote_only" if quote_words > 0 else "empty_text"
            if THIRD_LANGUAGE.search(text):
                third = True
            if NOTE_ONLY.match(text):
                reason = reason or "bracketed_note"
                literal = LITERAL_MARKERS["E"].get(text.lower().rstrip("."))
                if literal:
                    counts["marker_literal_text"] += 1
                    counts["marker_literal_contradicts_tag"] += int(literal != lang)
                    lang, paras_since, ivs_since, third = literal, 0, 0, False

            rows.append({
                "parliament": parliament, "session": session, "sitting": sitting, "date": date,
                "intervention_id": iv.get("id"), "intervention_type": iv.get("Type"),
                "paragraph_id": el.get("id"), "paragraph_seq": seq,
                "paragraph_order": in_iv_order,
                # cur_speaker was already switched above for an inline label.
                "speaker_label": label if reason == "collective_interjection" else cur_speaker,
                "speaker_source": cur_source,
                "speaker_dbid": cur_dbid if cur_source == "intervention" else None,
                "affiliation_type": cur_type if cur_source == "intervention" else None,
                "order_of_business": oob_title, "order_of_business_rubric": oob_rubric,
                "subject_heading": subject, "timestamp": timestamp,
                "floor_language": lang, "third_language": third,
                "paras_since_marker": paras_since, "ivs_since_marker": ivs_since,
                "text": text, "n_words": len(text.split()),
                "n_quote_words": quote_words, "exclusion_reason": reason,
            })
            seq += 1
            in_iv_order += 1
            paras_since += int(reason != "bracketed_note")

    df = pd.DataFrame(rows)
    if df.empty:
        return df, df, counts
    kept = df[df.exclusion_reason.isna()].drop(columns="exclusion_reason").reset_index(drop=True)
    excluded = df[df.exclusion_reason.notna()].reset_index(drop=True)
    return kept, excluded, counts


def parse_text_only(path: Path) -> pd.DataFrame:
    """For the French file: paragraph_seq, ids, floor_language and text only.

    Uses the same walk as parse_sitting so paragraph_seq lines up position by position.
    """
    root = etree.parse(str(path)).getroot()
    rows, lang, seq = [], "unknown", 0
    for el in root.iter():
        if el.tag == "FloorLanguage":
            lang = norm_lang(el.get("language"))
        elif el.tag == "ParaText":
            parent = el.getparent()
            iv = parent.getparent() if parent is not None else None
            if parent is None or parent.tag != "Content" or iv is None or iv.tag != "Intervention":
                continue
            _, label_el = inline_label(el)
            text, _ = paragraph_text(el, label_el)
            lang = LITERAL_MARKERS["F"].get(text.lower().rstrip("."), lang)
            rows.append({"paragraph_seq": seq, "intervention_id": iv.get("id"),
                         "paragraph_id": el.get("id"), "floor_language": lang, "text": text})
            seq += 1
    return pd.DataFrame(rows)
