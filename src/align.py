"""Match English and French paragraphs of a sitting.

Both files share the same sequence of (intervention id,
paragraph id) in all 15 sample sittings, so the primary method is positional.
If a sitting's sequences differ, matching falls back to
(intervention_id, paragraph_id, n-th occurrence) and flag what stays unmatched.
Unmatched paragraphs are kept, never dropped.

Output columns added to the English paragraph table:
  text_en        English-file text (original if floor_language == EN, else translation)
  text_fr        French-file text (original if floor_language == FR, else translation)
  original_text  text in the language actually spoken (None for 'Text'/'unknown')
  align_method   'positional' | 'id_fallback' | 'unmatched'
  lang_agrees    floor_language identical in both files (None if unmatched)
"""

from __future__ import annotations

import pandas as pd


def _keys(df: pd.DataFrame) -> pd.Series:
    """(intervention_id, paragraph_id, occurrence) key, robust to duplicate ids."""
    # dropna=False: a missing paragraph id must not turn the counter into floats
    # ("0.0" vs "0"), which silently broke every key in the sitting.
    occ = df.groupby(["intervention_id", "paragraph_id"], dropna=False).cumcount()
    return df.intervention_id.astype(str) + "|" + df.paragraph_id.astype(str) + "|" + occ.astype(str)


def _same_skeleton(en: pd.DataFrame, fr: pd.DataFrame) -> bool:
    """Same length, same intervention ids in order, and no conflicting paragraph ids.

    A paragraph id missing on either side counts as 'unknown', not as a conflict.
    """
    if len(en) != len(fr):
        return False
    if list(en.intervention_id) != list(fr.intervention_id):
        return False
    both = en.paragraph_id.notna().values & fr.paragraph_id.notna().values
    return bool((en.paragraph_id.values[both] == fr.paragraph_id.values[both]).all())


def align_sitting(en_all: pd.DataFrame, fr: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach French text to every English speech paragraph of one sitting.

    en_all: all English speech paragraphs (kept AND excluded), with paragraph_seq.
    fr:     output of parse.parse_text_only for the French file.
    Returns (en_all with alignment columns, summary dict).
    """
    en_all = en_all.sort_values("paragraph_seq").reset_index(drop=True)
    fr = fr.sort_values("paragraph_seq").reset_index(drop=True)
    seq_en = list(zip(en_all.intervention_id, en_all.paragraph_id))
    seq_fr = list(zip(fr.intervention_id, fr.paragraph_id))

    if seq_en == seq_fr or _same_skeleton(en_all, fr):
        # Some files lack paragraph ids for a few paragraphs (seen in the FR files
        # of 42-1 #47 and #48). If lengths and the intervention sequence match and
        # every id present in both files agrees, position is still reliable.
        method = "positional" if seq_en == seq_fr else "positional_missing_ids"
        merged = en_all.assign(text_fr=fr.text.values, fl_fr=fr.floor_language.values,
                               align_method=method)
    else:
        method = "id_fallback"
        en_all = en_all.assign(_k=_keys(en_all))
        fr = fr.assign(_k=_keys(fr))
        merged = en_all.merge(fr[["_k", "text", "floor_language"]]
                              .rename(columns={"text": "text_fr", "floor_language": "fl_fr"}),
                              on="_k", how="left").drop(columns="_k")
        merged["align_method"] = merged.text_fr.notna().map({True: "id_fallback", False: "unmatched"})

    merged = merged.rename(columns={"text": "text_en"})
    merged["lang_agrees"] = (merged.floor_language == merged.fl_fr).where(merged.fl_fr.notna())
    merged["original_text"] = None
    is_en, is_fr = merged.floor_language == "EN", merged.floor_language == "FR"
    merged.loc[is_en, "original_text"] = merged.loc[is_en, "text_en"]
    merged.loc[is_fr, "original_text"] = merged.loc[is_fr, "text_fr"]
    merged = merged.drop(columns="fl_fr")

    summary = {
        "method": method,
        "n_en": len(seq_en), "n_fr": len(seq_fr),
        "n_unmatched": int((merged.align_method == "unmatched").sum()),
        "n_fr_only": max(len(seq_fr) - int((merged.align_method != "unmatched").sum()), 0),
        "n_lang_disagree": int((merged.lang_agrees == False).sum()),  # noqa: E712
    }
    return merged, summary
