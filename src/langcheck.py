"""Automated checks of floor_language.

Usage:  .venv/bin/python -m src.langcheck     (after src.build)

floor_language comes from markers in the Hansard XML that say when the language
CHANGES; most speeches inherit it from an earlier marker. The worry is a missing
or misplaced marker. These checks use the text only. The flag has not been
checked against video. What each check can and cannot show is in
outputs/language_checks.txt.

Checks
  A  Markers: how many, how many repeat the current language, and whether markers
     typed as plain text agree with the tags.
  B  English and French files give the same flag.
  C  Language profiles of MPs, and a boundary test: MPs who nearly always use one
     language, speaking right after the OTHER language. A forgotten marker would
     show up as an unusual number of "wrong language" speeches exactly there.
  D  Spoken announcements ("I will continue in French"): does the flag follow?
  E  Does the text read like a translation? A classifier learns, from paragraphs
     that sit right after a marker, to tell which side is the original. If
     carrying the flag forward went wrong, its agreement with the flag would drop
     as the last marker gets further away. Development sample only (text is used).

Writes outputs/language_checks.json and outputs/language_checks.txt.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd

from src.describe import mp_paragraphs
from src.fetch import PROJECT_ROOT

PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"
SITTING = ["parliament", "session", "sitting"]
SEED = 20261226
from src.config import DEV_PARLIAMENTS  # noqa: E402
DOMINANT_SHARE = 0.99      # "nearly always one language"
DOMINANT_MIN_WORDS = 5000

ANNOUNCE = re.compile(
    r"\b(?:I will|I'll|I am going to|let me|allow me to|I would like to|I want to)\s+(?:now\s+|just\s+|also\s+)?"
    r"(?:continue|repeat|say|switch|speak|finish|conclude|ask|carry on|go on)\b[^.?!]{0,50}?\bin (French|English)\b", re.I)


# --- C: boundary test ----------------------------------------------------------

def intervention_starts(df: pd.DataFrame) -> pd.DataFrame:
    """First paragraph of each intervention plus the language in force just before it."""
    d = df.sort_values([*SITTING, "paragraph_seq"])
    prev = d.groupby(SITTING).floor_language.shift(1)
    first = d.assign(prev_lang=prev).drop_duplicates([*SITTING, "intervention_id"])
    return first[first.prev_lang.isin(["EN", "FR"])]


def dominant_language(mp: pd.DataFrame) -> pd.Series:
    """speaker_id -> 'EN'/'FR' for MPs with >= DOMINANT_SHARE of words in one language."""
    w = mp.pivot_table(index="speaker_id", columns="floor_language", values="n_words",
                       aggfunc="sum", fill_value=0).reindex(columns=["EN", "FR"], fill_value=0)
    total = w.sum(axis=1)
    w = w[total >= DOMINANT_MIN_WORDS]
    share = w.max(axis=1) / w.sum(axis=1)
    return w.idxmax(axis=1)[share >= DOMINANT_SHARE]


def boundary_test(df: pd.DataFrame) -> dict:
    """Off-language speech starts after same- vs other-language context.

    MPs are classified on even-numbered sittings and tested on odd ones, so the
    test paragraphs do not decide who counts as a one-language MP.
    """
    mp = mp_paragraphs(df)
    dom = dominant_language(mp[mp.sitting % 2 == 0])
    starts = intervention_starts(df[df.sitting % 2 == 1])
    starts = mp_paragraphs(starts)
    starts["dominant"] = starts.speaker_id.map(dom)
    starts = starts[starts.dominant.notna()]
    out = {}
    for lang, other in (("EN", "FR"), ("FR", "EN")):
        g = starts[starts.dominant == lang]
        after_same, after_other = g[g.prev_lang == lang], g[g.prev_lang == other]
        off_same = (after_same.floor_language == other)
        # After the other language, an off-language flag with no fresh marker is
        # either real speech in that language or a missing marker.
        off_other = (after_other.floor_language == other)
        out[f"{lang}_dominant"] = {
            "mps": int(g.speaker_id.nunique()),
            "starts_after_same_language": len(after_same),
            "off_language_after_same": int(off_same.sum()),
            "starts_after_other_language": len(after_other),
            "off_language_after_other": int(off_other.sum()),
        }
    return out


# --- D: announcements ------------------------------------------------------------

def announcement_test(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """When an MP announces a language, is that language flagged in the same or next paragraph?"""
    d = df.sort_values([*SITTING, "paragraph_seq"])
    nxt = d.groupby([*SITTING, "intervention_id"]).floor_language.shift(-1)
    target = d.text_en.str.extract(ANNOUNCE)[0].str.lower().map({"french": "FR", "english": "EN"})
    a = d.assign(next_lang=nxt, target=target)
    a = a[a.target.notna() & a.floor_language.isin(["EN", "FR"])]
    # Informative cases only: another paragraph follows in the same speech.
    a = a[a.next_lang.isin(["EN", "FR"])]
    a["followed"] = (a.floor_language == a.target) | (a.next_lang == a.target)
    return {"announcements_with_a_following_paragraph": len(a),
            "announced_language_flagged": int(a.followed.sum())}, a[~a.followed]


# --- E: translation classifier -----------------------------------------------------

def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+['’]?", text.lower())


def style_features(df: pd.DataFrame, vocab: dict[str, int]) -> np.ndarray:
    """Relative frequency of very common words in each file + log length ratio."""
    x = np.zeros((len(df), len(vocab) + 1), dtype=np.float32)
    for i, (en, fr) in enumerate(zip(df.text_en, df.text_fr)):
        for side, text in (("e:", en), ("f:", fr)):
            toks = tokens(text)
            for t in toks:
                j = vocab.get(side + t)
                if j is not None:
                    x[i, j] += 1 / len(toks)
        x[i, -1] = np.log(max(len(fr), 1) / max(len(en), 1))
    return x


def translation_test(df: pd.DataFrame, per_group: int = 6000, top: int = 300) -> list[dict]:
    """Agreement between a marker-blind classifier and the flag, by distance from the marker.

    Trained on paragraphs directly after a marker, for half the MPs; tested on the
    other half. Only the most common words are used, to limit learning from topics.
    """
    mp = mp_paragraphs(df[df.parliament.isin(DEV_PARLIAMENTS)])
    mp = mp[(mp.n_words >= 40) & mp.text_fr.notna()]
    rng = np.random.default_rng(SEED)
    ids = np.sort(mp.speaker_id.unique().astype(int))
    train_ids = set(rng.choice(ids, len(ids) // 2, replace=False))
    in_train = mp.speaker_id.astype(int).isin(train_ids)
    group = pd.Series(np.select(
        [mp.paras_since_marker == 0, mp.ivs_since_marker == 0, mp.ivs_since_marker <= 2,
         mp.ivs_since_marker <= 10],
        ["0 first paragraph after a marker", "1 later paragraph, same speech",
         "2 carried over 1-2 speeches", "3 carried over 3-10 speeches"],
        "4 carried over more than 10 speeches"), index=mp.index)

    def balanced(pool: pd.DataFrame, n: int) -> pd.DataFrame:
        k = min(n, *(int((pool.floor_language == l).sum()) for l in ("EN", "FR")))
        return pd.concat([pool[pool.floor_language == l].sample(k, random_state=SEED) for l in ("EN", "FR")])

    tr = balanced(mp[in_train & (group == "0 first paragraph after a marker")], per_group)
    vocab: dict[str, int] = {}
    for side, col in (("e:", "text_en"), ("f:", "text_fr")):
        count = Counter(t for s in tr[col] for t in tokens(s))
        for w, _ in count.most_common(top):
            vocab[side + w] = len(vocab)
    x, y = style_features(tr, vocab), np.where(tr.floor_language == "FR", 1.0, -1.0)
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    beta = np.linalg.solve(z.T @ z + 100 * np.eye(z.shape[1]), z.T @ y)  # ridge regression
    rows = []
    for name in sorted(group.unique()):
        te = balanced(mp[~in_train & (group == name)], per_group // 2)
        pred = ((style_features(te, vocab) - mu) / sd) @ beta > 0
        ok = pred == (te.floor_language == "FR").to_numpy()
        rows.append({"distance": name, "n": len(te), "agreement": float(ok.mean())})
    return rows


def main() -> None:
    cols = [*SITTING, "date", "paragraph_seq", "intervention_id", "presiding", "speaker_id",
            "speaker_name", "party", "floor_language", "third_language", "lang_agrees",
            "paras_since_marker", "ivs_since_marker", "n_words", "text_en", "text_fr"]
    df = pd.read_parquet(PROCESSED / "paragraphs.parquet", columns=cols)
    log = pd.read_csv(PROCESSED / "sitting_log.csv")
    mp = mp_paragraphs(df)
    res: dict = {}

    res["A_markers"] = {c: int(log[c].fillna(0).sum()) for c in log if c.startswith("marker_")}
    first = mp.drop_duplicates([*SITTING, "intervention_id"])
    res["A_markers"]["mp_speeches"] = len(first)
    res["A_markers"]["mp_speeches_with_language_carried_over"] = int((first.ivs_since_marker > 0).sum())
    res["B_files"] = {"paragraphs_compared": int(df.lang_agrees.notna().sum()),
                      "disagree": int(df.lang_agrees.eq(False).sum())}

    w = mp.pivot_table(index="speaker_id", columns="floor_language", values="n_words",
                       aggfunc="sum", fill_value=0)
    share = (w.FR / w.sum(axis=1))[w.sum(axis=1) >= DOMINANT_MIN_WORDS]
    bloc = mp[mp.party == "Bloc Québécois"]
    res["C_profiles"] = {
        "mps_with_min_words": len(share), "french_share_over_99pct": int((share > 0.99).sum()),
        "french_share_1_to_99pct": int(share.between(0.01, 0.99).sum()),
        "french_share_under_1pct": int((share < 0.01).sum()),
        "bloc_words": int(bloc.n_words.sum()),
        "bloc_words_flagged_english": int(bloc[bloc.floor_language == "EN"].n_words.sum())}
    res["C_boundary"] = boundary_test(df)
    res["D_announcements"], missed = announcement_test(df)
    res["E_translation"] = translation_test(df)

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "language_checks.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    lines = ["AUTOMATED LANGUAGE CHECKS (floor_language has NOT been checked against video)", "",
             json.dumps(res, indent=2, ensure_ascii=False), "",
             "Announcements not followed by the announced language (up to 25):"]
    lines += [f"  {r.date.date()} {r.speaker_name} flag={r.floor_language}->{r.next_lang}: ...{r.text_en[-200:]}"
              for r in missed.head(25).itertuples()]
    (OUTPUTS / "language_checks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
