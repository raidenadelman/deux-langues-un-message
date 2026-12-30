"""The pre-registered French vs English models.

Usage:  .venv/bin/python -m src.models            development sample (42nd-43rd)
        .venv/bin/python -m src.models holdout    44th Parliament, run once

The holdout was opened once, on 2026-12-26. The holdout run refuses to
start if its results already exist or if any tracked file has uncommitted changes, so the
result can always be traced to a commit. The 45th Parliament is always refused.

Main model, per measure (percentage points):
  measure = French + MP-in-Parliament + heading-in-Parliament + order of business
            + session + language of the previous speaker
Fixed effects are removed by repeated averaging ("alternating projections"),
which gives the same French coefficient as thousands of dummy variables would.
Standard errors are clustered by MP, with a G/(G-1) correction and G-1 degrees of freedom.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.linalg import lsmr

from src import config as C
from src.describe import mp_paragraphs
from src.fetch import PROJECT_ROOT
from src.measures import measure
from src.validation import analysis_population

SITTING = ["parliament", "session", "sitting"]
# hypothesis -> (measure, predicted sign; 0 = "about equal", margin in percentage points)
HYPOTHESES = {"H1": ("quebec", 1, 1.0), "H2": ("canadians", -1, 2.0),
              "H3": ("provinces", 1, 1.0), "H4": ("attack", 0, 2.0)}


HOLDOUT_CSV = PROJECT_ROOT / "outputs" / "models_holdout.csv"


def check_parliaments(parliaments, open_holdout: bool = False) -> None:
    """Allow the development sample, or exactly the holdout when it is opened on purpose."""
    if open_holdout and set(parliaments) == set(C.HOLDOUT_PARLIAMENTS):
        return
    if not set(parliaments) <= set(C.DEV_PARLIAMENTS):
        raise PermissionError("only the development sample may be used unless the holdout is opened on purpose")


def check_first_opening(results=HOLDOUT_CSV) -> str:
    """Stop if the holdout was already run or tracked files changed; return the commit used."""
    if results.exists():
        raise SystemExit(f"{results.name} already exists: the holdout is opened only once")
    git = lambda *a: subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("commit all changes before opening the holdout")
    return git("rev-parse", "HEAD")


# --- Data ------------------------------------------------------------------------

def previous_speaker_language(mp: pd.DataFrame) -> pd.Series:
    """Language of the last paragraph by a DIFFERENT MP in the same sitting ('none' if none).

    `mp` must hold every MP's paragraphs (chair already removed), not just bilingual MPs.
    """
    d = mp.sort_values([*SITTING, "paragraph_seq"])
    before = d.groupby(SITTING)[["speaker_id", "floor_language"]].shift(1)
    new_turn = before.speaker_id.isna() | (before.speaker_id != d.speaker_id)
    # At the start of a turn, the paragraph just before is the previous speaker's last one.
    lang = before.floor_language.fillna("none").where(new_turn)
    turn = new_turn.cumsum()
    return lang.groupby(turn).transform("first").reindex(mp.index)


def load(parliaments=C.DEV_PARLIAMENTS, open_holdout: bool = False) -> pd.DataFrame:
    """Analysis paragraphs with measures and controls."""
    check_parliaments(parliaments, open_holdout)
    everyone = mp_paragraphs(pd.read_parquet(
        PROJECT_ROOT / "data" / "processed" / "paragraphs.parquet",
        columns=[*SITTING, "paragraph_seq", "speaker_id", "floor_language", "presiding",
                 "third_language", "lang_agrees"],
        filters=[("parliament", "in", list(parliaments))]))
    everyone["previous_language"] = previous_speaker_language(everyone)
    d = analysis_population(parliaments).merge(
        everyone[[*SITTING, "paragraph_seq", "previous_language"]],
        on=[*SITTING, "paragraph_seq"], how="left", validate="one_to_one")
    assert d.previous_language.notna().all()
    print(f"Usable MP paragraphs: {len(everyone):,}; kept {len(d):,}; left out {len(everyone) - len(d):,} "
          f"(MP not bilingual in that Parliament, or under {C.MIN_WORDS} words)")
    d["french"] = (d.floor_language == "FR").astype(float)
    parl = d.parliament.astype(str)
    d["mp_fe"] = parl + "|" + d.speaker_id.astype(str)
    d["heading_fe"] = parl + "|" + d.subject_heading.fillna("(none)").str.casefold()
    d["session_fe"] = parl + "|" + d.session.astype(str)
    d["speech_fe"] = (d[SITTING].astype(str).agg("|".join, axis=1) + "|" + d.intervention_id.astype(str)
                      + "|" + d.speaker_id.astype(str))
    with ProcessPoolExecutor(max_workers=4) as pool:      # speed only: measure in four parts
        cuts = np.linspace(0, len(d), 5).astype(int)
        parts = pool.map(measure, [d.iloc[a:b][["text_en", "text_fr", "party"]] for a, b in zip(cuts, cuts[1:])])
        return pd.concat([d, pd.concat(parts)], axis=1)


# --- Estimation ---------------------------------------------------------------------

def remove_fixed_effects(x: np.ndarray, groups: list[np.ndarray], tol: float = 1e-10,
                         max_iter: int = 5000) -> np.ndarray:
    """Subtract group averages for each grouping in turn until nothing changes."""
    x = x.astype(float).copy()
    codes = [pd.factorize(g)[0] for g in groups]
    counts = [np.bincount(c) for c in codes]
    for _ in range(max_iter):
        change = 0.0
        for c, n in zip(codes, counts):
            mean = np.bincount(c, weights=x) / n
            x -= mean[c]
            change = max(change, float(np.abs(mean).max()))
        if change < tol:
            return x
    raise RuntimeError("fixed effects did not converge")


def fit(y: np.ndarray, french: np.ndarray, groups: list[np.ndarray], cluster: np.ndarray) -> dict:
    """French coefficient with clustered standard error and 95% interval, in percentage points."""
    return estimate(remove_fixed_effects(100 * np.asarray(y, float), groups),
                    remove_fixed_effects(np.asarray(french, float), groups), cluster)


def estimate(yy: np.ndarray, xx: np.ndarray, cluster: np.ndarray) -> dict:
    """The regression itself, once fixed effects are removed from both sides."""
    b = (xx @ yy) / (xx @ xx)
    code, names = pd.factorize(cluster)
    score = np.bincount(code, weights=xx * (yy - b * xx))
    g = len(names)
    se = np.sqrt(g / (g - 1) * (score @ score)) / (xx @ xx)
    half = stats.t.ppf(0.975, g - 1) * se
    return {"effect": b, "se": se, "low": b - half, "high": b + half, "mps": g, "n": len(yy)}


def second_solver(y: np.ndarray, french: np.ndarray, groups: list[np.ndarray]) -> float:
    """French coefficient from sparse dummy variables: an independent check on `fit`."""
    n = len(y)
    blocks = [sparse.csr_matrix(np.asarray(french, float)[:, None])]
    for g in groups:
        code, names = pd.factorize(g)
        blocks.append(sparse.csr_matrix((np.ones(n), (np.arange(n), code)), shape=(n, len(names))))
    return float(lsmr(sparse.hstack(blocks).tocsr(), 100 * np.asarray(y, float),
                      atol=1e-12, btol=1e-12, maxiter=20000)[0][0])


def p_difference(r: dict) -> float:
    """Two-sided test of 'no difference'."""
    return float(2 * stats.t.sf(abs(r["effect"]) / r["se"], r["mps"] - 1))


def p_equivalence(r: dict, margin: float) -> float:
    """Twice the larger one-sided p for 'the difference is at least `margin`' (max 1)."""
    df = r["mps"] - 1
    above_low = stats.t.sf((r["effect"] + margin) / r["se"], df)
    below_high = stats.t.cdf((r["effect"] - margin) / r["se"], df)
    return float(min(1.0, 2 * max(above_low, below_high)))


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the original order."""
    order, out, running = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def verdict(sign: int, margin: float, p_adj: float, main: dict, french_file: dict, speech: dict) -> str:
    """The decision rules, fixed in advance. The first rule that applies wins."""
    inside = lambda r: -margin < r["low"] and r["high"] < margin
    significant = p_adj < 0.05
    if sign == 0:
        if significant and inside(french_file):
            return "supported"
        if main["low"] > margin or main["high"] < -margin:
            return "wrong"
        return "inconclusive"
    if inside(main):
        return "wrong: too small to matter"
    if significant and main["effect"] * sign < 0:
        return "wrong: opposite direction"
    if significant and all(r["effect"] * sign > 0 for r in (main, french_file, speech)):
        return "supported"
    return "inconclusive"


def run(d: pd.DataFrame) -> pd.DataFrame:
    """All three versions of every hypothesis, Holm adjustment and verdicts."""
    controls = [d[c].to_numpy() for c in ("mp_fe", "heading_fe", "order_of_business_clean",
                                          "session_fe", "previous_language")]
    both = d[d.groupby("speech_fe").french.transform("nunique") == 2]
    # Speed only: remove fixed effects once per column, a few columns at a time.
    controls = [pd.factorize(c)[0] for c in controls]
    columns = ["french"] + [m + side for m, _, _ in HYPOTHESES.values() for side in ("_en", "_fr")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {c: pool.submit(remove_fixed_effects, (1 if c == "french" else 100) * d[c].to_numpy(float), controls)
                for c in columns}
        clean = {c: j.result() for c, j in jobs.items()}
    rows = []
    for h, (m, sign, margin) in HYPOTHESES.items():
        res = {"main": estimate(clean[m + "_en"], clean["french"], d.speaker_id),
               "french_file": estimate(clean[m + "_fr"], clean["french"], d.speaker_id),
               "same_speech": fit(both[m + "_en"], both.french, [both.speech_fe.to_numpy()], both.speaker_id)}
        p = p_difference(res["main"]) if sign else p_equivalence(res["main"], margin)
        rows.append({"hypothesis": h, "measure": m, "sign": sign, "margin": margin, "res": res, "p": p,
                     "english_rate": 100 * d.loc[d.french == 0, m + "_en"].mean(),
                     "french_rate": 100 * d.loc[d.french == 1, m + "_en"].mean()})
    for r, adj in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = adj
        r["verdict"] = verdict(r["sign"], r["margin"], adj, r["res"]["main"], r["res"]["french_file"],
                               r["res"]["same_speech"])
    flat = []
    for r in rows:
        for version, x in r["res"].items():
            main = version == "main"
            flat.append({"hypothesis": r["hypothesis"], "measure": r["measure"], "version": version, **x,
                         "margin": r["margin"], "p": r["p"] if main else np.nan,
                         "p_holm": r["p_holm"] if main else np.nan,
                         "raw_rate_english": r["english_rate"] if main else np.nan,
                         "raw_rate_french": r["french_rate"] if main else np.nan,
                         "rule_outcome": r["verdict"] if main else ""})
    return pd.DataFrame(flat)


def main(holdout: bool = False) -> None:
    if holdout:
        print(f"HOLDOUT: 44th Parliament, opened once, code at commit {check_first_opening()}")
        d = load(C.HOLDOUT_PARLIAMENTS, open_holdout=True)
    else:
        print("DEVELOPMENT SAMPLE ONLY (42nd-43rd). These results decide nothing.")
        d = load()
    print(f"{len(d):,} paragraphs, {int(d.french.sum()):,} in French, {d.speaker_id.nunique()} MPs, "
          f"{d.heading_fe.nunique():,} headings; previous speaker: {d.previous_language.value_counts().to_dict()}\n")
    out = run(d)
    path = HOLDOUT_CSV if holdout else PROJECT_ROOT / "outputs" / "models_development.csv"
    out.to_csv(path, index=False, float_format="%.5g")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(out.round(4).to_string(index=False))
    print("\nSecond solver, main model:")
    groups = [d[c].to_numpy() for c in ("mp_fe", "heading_fe", "order_of_business_clean", "session_fe", "previous_language")]
    for h, (m, _, _) in HYPOTHESES.items():
        print(f"  {h} {m}: {second_solver(d[m + '_en'].to_numpy(float), d.french.to_numpy(), groups):.4f}")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["holdout"]):
        raise SystemExit("usage: python -m src.models [holdout]")
    main(holdout=sys.argv[1:] == ["holdout"])
