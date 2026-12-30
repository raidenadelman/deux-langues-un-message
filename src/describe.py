"""Descriptive tables and charts.

Usage:  .venv/bin/python -m src.describe

Reads data/processed/paragraphs.parquet and writes:
  outputs/bilingual_mps.csv
  outputs/language_summary.csv
  outputs/french_share_by_party_year.png
  outputs/french_share_by_order_of_business.png

Population for every measure here: MP paragraphs only (chair occupants excluded),
spoken in EN or FR (written 'Text' excluded), linked to a PersonId, not in a third
language, and with the same language flag in the English and French files.
Word counts are in the ORIGINAL language, i.e. the words the MP actually said.
"""

from __future__ import annotations

import textwrap

import pandas as pd

from src.fetch import PROJECT_ROOT
from src.style import GREEN, INK, INK_2, RULE, percent, plt

PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# Bilingual-MP definition. ONE constant, documented:
# an MP counts as bilingual in a Parliament if they said at least this many
# words in English AND at least this many words in French, counting original-
# language words in their own (non-chair) speech paragraphs in that Parliament.
# ---------------------------------------------------------------------------
from src.config import BILINGUAL_MIN_WORDS  # noqa: E402

SOURCE_NOTE = ("Source: House of Commons Hansard XML (ourcommons.ca), 42nd–45th Parliaments; "
               "member data from ourcommons.ca. MP speech only, chair excluded; words in original language.")

MAIN_PARTIES = ["Liberal", "Conservative", "NDP", "Bloc Québécois", "Green"]


def mp_paragraphs(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to the analysis population described in the module docstring."""
    keep = ((~df.presiding.fillna(False)) & df.floor_language.isin(["EN", "FR"])
            & df.speaker_id.notna())
    # Columns absent in small test tables are simply not applied.
    if "third_language" in df:
        keep &= ~df.third_language
    if "lang_agrees" in df:
        keep &= df.lang_agrees.ne(False)
    return df[keep].copy()


def words_by_mp(df: pd.DataFrame) -> pd.DataFrame:
    """Words in EN and FR per (Parliament, MP), with party/province on their last day."""
    mp = mp_paragraphs(df)
    w = (mp.pivot_table(index=["parliament", "speaker_id"], columns="floor_language",
                        values="n_words", aggfunc="sum", fill_value=0)
         .rename(columns={"EN": "words_en", "FR": "words_fr"}).reset_index())
    for col in ("words_en", "words_fr"):
        if col not in w:
            w[col] = 0
    last = (mp.sort_values("date").groupby(["parliament", "speaker_id"])
            [["speaker_name", "party", "province", "riding"]].last().reset_index())
    w = w.merge(last, on=["parliament", "speaker_id"])
    w["words_total"] = w.words_en + w.words_fr
    w["french_share"] = w.words_fr / w.words_total
    # Balance: 1 = exactly half and half, 0 = one language only.
    w["balance"] = 1 - (w.french_share - 0.5).abs() * 2
    return w


def bilingual_mps(df: pd.DataFrame, min_words: int = BILINGUAL_MIN_WORDS) -> pd.DataFrame:
    """MPs with >= min_words in EACH language within a Parliament."""
    w = words_by_mp(df)
    w["bilingual"] = (w.words_en >= min_words) & (w.words_fr >= min_words)
    return w


def language_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Paragraphs and words by Parliament and party, with French share of words."""
    mp = mp_paragraphs(df)
    g = mp.groupby(["parliament", "party", "floor_language"]).agg(
        paragraphs=("n_words", "size"), words=("n_words", "sum")).unstack(fill_value=0)
    g.columns = [f"{a}_{b.lower()}" for a, b in g.columns]
    g = g.reset_index()
    for c in ("paragraphs_en", "paragraphs_fr", "words_en", "words_fr"):
        if c not in g:
            g[c] = 0
    g["french_share_words"] = g.words_fr / (g.words_en + g.words_fr)
    g["n_mps"] = g.apply(lambda r: mp[(mp.parliament == r.parliament) & (mp.party == r.party)]
                         .speaker_id.nunique(), axis=1)
    return g


def chart_party_year(df: pd.DataFrame, path) -> pd.DataFrame:
    """Small multiples: French share of words by calendar year, one panel per party."""
    mp = mp_paragraphs(df)
    mp["year"] = pd.to_datetime(mp.date).dt.year
    by = mp.pivot_table(index=["year", "party"], columns="floor_language", values="n_words",
                        aggfunc="sum", fill_value=0).reset_index()
    by["share"] = by.FR / (by.EN + by.FR)
    allmp = mp.pivot_table(index="year", columns="floor_language", values="n_words", aggfunc="sum")
    allmp = (allmp.FR / (allmp.EN + allmp.FR)).rename("share")

    fig, axes = plt.subplots(1, len(MAIN_PARTIES), figsize=(12, 4), sharey=True)
    fig.subplots_adjust(left=0.012, right=0.99, top=0.72, bottom=0.2, wspace=0.08)
    for ax, party in zip(axes, MAIN_PARTIES):
        sub = by[by.party == party].sort_values("year")
        ax.plot(allmp.index, allmp.values, color=RULE, linewidth=1.5)
        ax.plot(sub.year, sub.share, color=GREEN, linewidth=2.6, clip_on=False)
        first, last = sub.iloc[0], sub.iloc[-1]
        for r, side, x in ((first, "right", allmp.index.min() - 0.5), (last, "left", allmp.index.max() + 0.5)):
            ax.text(x, r.share, percent(r.share), ha=side, va="center", fontsize=10.5, fontweight="bold")
        ax.set_xlim(allmp.index.min() - 3.6, allmp.index.max() + 3.6)
        ax.spines["bottom"].set_bounds(allmp.index.min(), allmp.index.max())
        ax.set_title(party, fontsize=13, loc="left", pad=10)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([allmp.index.min(), allmp.index.max()])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5)
    fig.text(0.012, 0.91, "How much of each party's speech is in French", fontsize=17, fontweight="bold")
    fig.text(0.012, 0.845, "Share of words spoken by MPs. Grey line: all MPs together.", fontsize=11, color=INK_2)
    fig.text(0.012, 0.035, SOURCE_NOTE + "\nParty as printed on the day. 2015 covers December only; "
             "2026 runs to 26 November.", fontsize=8.5, color=INK_2, linespacing=1.4)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return by


def chart_order_of_business(df: pd.DataFrame, path, top: int = 12) -> pd.DataFrame:
    """Horizontal bars: French share of words by order of business (largest categories)."""
    mp = mp_paragraphs(df)
    mp["oob"] = mp.order_of_business_clean
    g = mp.pivot_table(index="oob", columns="floor_language", values="n_words", aggfunc="sum",
                       fill_value=0)
    g["total"] = g.EN + g.FR
    g["share"] = g.FR / g.total
    g = g.sort_values("total", ascending=False).head(top).sort_values("share")

    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.subplots_adjust(left=0.33, right=0.95, top=0.83, bottom=0.12)
    table, g = g, g[(g.total >= 1e6) & (g.index != "(NONE)")]    # tiny categories stay in the printed table
    names = [n.capitalize() for n in g.index]
    ax.barh(names, g.share, color=GREEN, height=0.62)
    overall = mp[mp.floor_language == "FR"].n_words.sum() / mp.n_words.sum()
    ax.plot([overall, overall], [-0.5, len(g) - 0.5], color=INK, linewidth=1)
    ax.text(overall, len(g) - 0.42, f"all speech {percent(overall)}", ha="center", va="bottom", fontsize=9.5, color=INK_2)
    for y, share in enumerate(g.share):
        ax.text(share - 0.005, y, percent(share), va="center", ha="right", fontsize=10.5, color="white", fontweight="bold")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0, labelsize=11.5)
    fig.text(0.012, 0.935, "Where French is spoken most in the House", fontsize=17, fontweight="bold")
    fig.text(0.012, 0.89, "French share of MPs' words, for types of business with over a million words", fontsize=11, color=INK_2)
    fig.text(0.012, 0.03, "\n".join(textwrap.wrap(SOURCE_NOTE, 120)), fontsize=8.5, color=INK_2, linespacing=1.4)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return table


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    df = pd.read_parquet(PROCESSED / "paragraphs.parquet")

    b = bilingual_mps(df)
    b.sort_values(["parliament", "balance"], ascending=[True, False]).to_csv(
        OUTPUTS / "bilingual_mps.csv", index=False)
    bil = b[b.bilingual]
    print(f"BILINGUAL MPs (>= {BILINGUAL_MIN_WORDS} original-language words in EACH language per Parliament)")
    print("  MP-Parliaments with any speech:", len(b), "| bilingual:", len(bil),
          "| distinct bilingual people:", bil.speaker_id.nunique())
    print("  by Parliament:", bil.groupby("parliament").size().to_dict())
    print("  by party:", bil.groupby("party").size().sort_values(ascending=False).to_dict())
    print("  by province:", bil.groupby("province").size().sort_values(ascending=False).to_dict())
    top = bil.sort_values("balance", ascending=False).head(20)
    print("\n  20 most balanced (MP-Parliament):")
    print(top[["parliament", "speaker_name", "party", "province", "words_en", "words_fr",
               "french_share"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    s = language_summary(df)
    s.to_csv(OUTPUTS / "language_summary.csv", index=False)
    print("\nLANGUAGE SUMMARY (French share of words, by Parliament x main party)")
    print(s[s.party.isin(MAIN_PARTIES)].pivot(index="party", columns="parliament",
          values="french_share_words").round(3).to_string())

    chart_party_year(df, OUTPUTS / "french_share_by_party_year.png")
    g = chart_order_of_business(df, OUTPUTS / "french_share_by_order_of_business.png")
    print("\nORDER OF BUSINESS (French share of words)")
    print(g[["total", "share"]].sort_values("share", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
