"""Validation samples for the word lists.

Usage:
  .venv/bin/python -m src.validation draw     draw the samples (never overwrites)
  .venv/bin/python -m src.validation score    score the word lists against the labels
  .venv/bin/python -m src.validation human    only the human check of "attack"

Samples come from the analysis population: bilingual MPs, development Parliaments,
paragraphs of at least MIN_WORDS words. Half were spoken in French, half in English.

  tune  used to improve the word lists
  test  scored once, after the lists are final
  human a short subset of `test`, labelled by the author without seeing the AI labels

The samples are AI-labelled. The only human labels are the
author's 50 "attack" answers in human_labels.csv.
The definitions are in data/validation/codebook.md.
"""

from __future__ import annotations

import sys

import pandas as pd

from src import config as C
from src.describe import bilingual_mps, mp_paragraphs
from src.fetch import PROJECT_ROOT
from src.measures import BINARY, measure, pick_original

VAL = PROJECT_ROOT / "data" / "validation"
KEY = ["parliament", "session", "sitting", "paragraph_seq"]
QUESTIONS = ["quebec", "canadians", "provinces", "attack", "dollars", "spending", "negative", "number"]
HUMAN_QUESTIONS = ["attack"]


def analysis_population(parliaments=C.DEV_PARLIAMENTS) -> pd.DataFrame:
    """Paragraphs of >= MIN_WORDS words by MPs who are bilingual in that Parliament.

    Reads only the requested Parliaments from disk, so holdout text is never loaded.
    """
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "paragraphs.parquet",
                         filters=[("parliament", "in", list(parliaments))])
    b = bilingual_mps(df)
    pairs = b.loc[b.bilingual, ["parliament", "speaker_id"]]
    pop = mp_paragraphs(df).merge(pairs, on=["parliament", "speaker_id"])
    return pop[pop.n_words >= C.MIN_WORDS].reset_index(drop=True)


def draw(pop: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Draw tune and test samples: equal French and English, one paragraph per speech."""
    one = pop.sample(frac=1, random_state=C.VALIDATION_SEED).drop_duplicates(
        ["parliament", "session", "sitting", "intervention_id"])
    out, n = {"tune": [], "test": []}, C.N_TUNE_PER_LANGUAGE
    for lang in ("EN", "FR"):
        rows = one[one.floor_language == lang].head(n + C.N_TEST_PER_LANGUAGE)
        out["tune"].append(rows.iloc[:n])
        out["test"].append(rows.iloc[n:])
    return {k: pd.concat(v).sample(frac=1, random_state=C.VALIDATION_SEED).reset_index(drop=True)
            .assign(id=lambda d, k=k: [f"{k}{i:03d}" for i in range(1, len(d) + 1)]) for k, v in out.items()}


def human_rows(test: pd.DataFrame) -> pd.DataFrame:
    """Short test paragraphs for the human check, equal French and English, shuffled."""
    short = test[test.n_words <= C.HUMAN_MAX_WORDS]
    pick = pd.concat([short[short.floor_language == l].head(C.N_HUMAN_PER_LANGUAGE) for l in ("EN", "FR")])
    return pick.sample(frac=1, random_state=C.VALIDATION_SEED).reset_index(drop=True)


def draw_and_save() -> None:
    if (VAL / "sample_key.csv").exists():
        raise SystemExit("samples already drawn; delete data/validation/*.csv by hand to redraw")
    samples = draw(analysis_population())
    VAL.mkdir(parents=True, exist_ok=True)
    pd.concat([s[["id", *KEY, "floor_language"]] for s in samples.values()]).to_csv(
        VAL / "sample_key.csv", index=False)
    for name, s in samples.items():
        s[["id", "original_text"]].rename(columns={"original_text": "text"}).to_csv(
            VAL / f"{name}_texts.csv", index=False)
    own = human_rows(samples["test"])[["id", "original_text"]].rename(columns={"original_text": "text"})
    for q in (*HUMAN_QUESTIONS, "done"):
        own[q] = ""
    # utf-8-sig so that Excel shows the accents correctly.
    own.to_csv(VAL / "human_labels.csv", index=False, encoding="utf-8-sig")
    print({k: len(v) for k, v in samples.items()}, "human sheet:", len(own))


# --- Scoring ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion (reliable for small samples)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return mid - half, mid + half


def precision_recall(truth: pd.Series, found: pd.Series) -> dict:
    """Precision and recall of `found` against `truth`, with 95% intervals."""
    truth, found = truth.astype(bool), found.astype(bool)
    tp = int((truth & found).sum())
    pl, ph = wilson(tp, int(found.sum()))
    rl, rh = wilson(tp, int(truth.sum()))
    return {"yes_labels": int(truth.sum()), "found": int(found.sum()), "correct": tp,
            "precision": tp / found.sum() if found.any() else float("nan"), "p_low": pl, "p_high": ph,
            "recall": tp / truth.sum() if truth.any() else float("nan"), "r_low": rl, "r_high": rh}


def kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa: agreement beyond chance (1 = perfect, 0 = chance)."""
    a, b = a.astype(bool), b.astype(bool)
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if chance == 1 else ((a == b).mean() - chance) / (1 - chance)


def load_labelled(name: str, pop: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(paragraph rows + AI labels, measures) for the 'tune' or 'test' sample."""
    key = pd.read_csv(VAL / "sample_key.csv").drop(columns="floor_language")
    labels = pd.read_csv(VAL / f"{name}_ai_labels.csv").rename(columns={q: "ai_" + q for q in QUESTIONS})
    d = labels.merge(key, on="id").merge(pop, on=KEY, how="left", validate="one_to_one")
    assert d.original_text.notna().all(), "a labelled paragraph is missing from the population"
    return d, measure(d)


def score(name: str, pop: pd.DataFrame) -> pd.DataFrame:
    """Precision and recall of every measure, overall and by language spoken.

    text = "original": measured in the language spoken. "en" / "fr": everybody
    measured on the English / French file, which is how languages will be compared.
    If recall differs by language spoken on the SAME file, the measure itself
    could produce a fake French-English difference.
    """
    d, m = load_labelled(name, pop)
    rows = []
    for q, text in ((q, t) for t in ("original", "en", "fr") for q in BINARY):
        found = pick_original(m, d.floor_language, q) if text == "original" else m[f"{q}_{text}"]
        for group, mask in (("all", d.floor_language.notna()), ("EN", d.floor_language == "EN"),
                            ("FR", d.floor_language == "FR")):
            rows.append({"sample": name, "text": text, "measure": q, "spoken": group, "n": int(mask.sum()),
                         **precision_recall(d.loc[mask, "ai_" + q], found[mask])})
    return pd.DataFrame(rows)


def show_errors(name: str, pop: pd.DataFrame, q: str) -> None:
    """Print misses and false alarms for one measure (tuning sample only)."""
    assert name == "tune", "the test sample must not be used to improve the lists"
    d, m = load_labelled(name, pop)
    found = pick_original(m, d.floor_language, q)
    for title, mask in (("MISSED", d["ai_" + q].astype(bool) & ~found), ("FALSE ALARM", ~d["ai_" + q].astype(bool) & found)):
        for r in d[mask].itertuples():
            print(f"{q} {title} {r.id}: {r.original_text[:260]}")


def cross_language(pop: pd.DataFrame, n: int = 20000) -> pd.DataFrame:
    """Same paragraph, English list vs French list: do they give the same answer?

    Pooled over both spoken languages on purpose. No French-vs-English outcome
    comparison is made or printed here.
    """
    s = pop.sample(min(n, len(pop)), random_state=C.VALIDATION_SEED)
    m = measure(s)
    return pd.DataFrame([{"measure": q, "n": len(s), "share_yes_en_list": m[q + "_en"].mean(),
                          "share_yes_fr_list": m[q + "_fr"].mean(),
                          "same_answer": (m[q + "_en"] == m[q + "_fr"]).mean(),
                          "kappa": kappa(m[q + "_en"], m[q + "_fr"])} for q in BINARY])


def human_agreement() -> str:
    """Compare the author's blind labels with the AI labels."""
    own = pd.read_csv(VAL / "human_labels.csv", encoding="utf-8-sig")
    done = own[own.done.notna()]
    if done.empty:
        return "The human sheet is not filled in."
    ai = pd.read_csv(VAL / "test_ai_labels.csv")
    d = done.merge(ai, on="id", suffixes=("_human", "_ai"))
    lines = [f"Human vs AI labels on {len(d)} paragraphs:"]
    for q in HUMAN_QUESTIONS:
        a, b = d[q + "_human"].fillna(0).astype(int), d[q + "_ai"]
        low, high = wilson(int((a == b).sum()), len(d))
        lines.append(f"  {q:10s} same answer {(a == b).mean():.0%} (95% interval {low:.0%} to {high:.0%}), kappa {kappa(a, b):.2f} (human yes {a.sum()}, AI yes {b.sum()})")
    return "\n".join(lines)


def human_vs_list(pop: pd.DataFrame) -> pd.DataFrame:
    """Score the attack word list against the human labels."""
    own = pd.read_csv(VAL / "human_labels.csv", encoding="utf-8-sig")
    own = own[own.done.notna()][["id", "attack"]].rename(columns={"attack": "human_attack"})
    d = (own.merge(pd.read_csv(VAL / "sample_key.csv"), on="id", validate="one_to_one")
         .merge(pop.drop(columns="floor_language"), on=KEY, validate="one_to_one"))
    assert len(d) == len(own)
    m = measure(d)
    return pd.DataFrame([{"text": t, "spoken": g, "n": int(mask.sum()),
                          **precision_recall(d.loc[mask, "human_attack"], m.loc[mask, f"attack_{t}"])}
                         for t in ("en", "fr") for g, mask in (("all", d.floor_language.notna()),
                                                              ("EN", d.floor_language == "EN"),
                                                              ("FR", d.floor_language == "FR"))])


def human_report(pop: pd.DataFrame) -> None:
    """Print the human check and save it to outputs/human_check.txt."""
    text = (human_agreement() + "\n\nATTACK WORD LIST vs THE HUMAN LABELS\n"
            + human_vs_list(pop).round(2).to_string(index=False))
    (PROJECT_ROOT / "outputs" / "human_check.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def report() -> None:
    """Score both samples, compare the two languages' lists, and write the tables."""
    pop = analysis_population()
    scores = pd.concat([score("tune", pop), score("test", pop)], ignore_index=True)
    scores.to_csv(PROJECT_ROOT / "outputs" / "validation_scores.csv", index=False, float_format="%.3f")
    cross = cross_language(pop)
    cross.to_csv(PROJECT_ROOT / "outputs" / "validation_cross_language.csv", index=False, float_format="%.3f")
    print(f"Development population: {len(pop):,} paragraphs, {pop.speaker_id.nunique()} bilingual MPs")
    print("\nWORD LISTS vs AI LABELS (not human ones)")
    print(scores.round(2).to_string(index=False))
    print("\nENGLISH LIST vs FRENCH LIST ON THE SAME PARAGRAPHS")
    print(cross.round(3).to_string(index=False))
    print()
    human_report(pop)


if __name__ == "__main__":
    if sys.argv[1:] == ["draw"]:
        draw_and_save()
    elif sys.argv[1:] == ["human"]:
        human_report(analysis_population())
    elif sys.argv[1:] == ["score"]:
        report()
    else:
        raise SystemExit(__doc__)
