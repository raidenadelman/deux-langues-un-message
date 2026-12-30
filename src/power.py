"""The smallest French-English difference the design could detect, estimated without computing the real one.

Usage:  .venv/bin/python -m src.power

Development sample only. The French/English labels are SHUFFLED before any model
is run, so the real difference is never computed. What survives the shuffle is the
noise level: the standard error the design would have. The smallest difference
found 80% of the time by a two-sided 5% test is about 2.8 standard errors.

Two designs:
  same MP      paragraphs compared within an MP and Parliament, controlling for order of
               business and session; labels shuffled between that MP's speeches
  same speech  only speeches that use both languages, compared within the speech;
               labels shuffled between that speech's paragraphs
Standard errors are clustered by MP.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.fetch import PROJECT_ROOT
from src.measures import measure
from src.validation import analysis_population

SPEECH = ["parliament", "session", "sitting", "intervention_id"]
OUTCOMES = ["quebec", "canadians", "provinces", "attack", "dollars", "spending", "negative", "number"]
MDE_FACTOR = 2.8     # 1.96 (two-sided 5%) + 0.84 (80% power)


def shuffle_between_speeches(d: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Give each speech the French share of another speech by the same MP, at random."""
    sp = d.groupby([*SPEECH, "speaker_id"], sort=False).french.mean().reset_index()
    sp["fake"] = sp.groupby(["parliament", "speaker_id"]).french.transform(lambda s: rng.permutation(s.to_numpy()))
    return d.merge(sp[[*SPEECH, "fake"]], on=SPEECH, how="left", validate="many_to_one").fake.to_numpy()


def shuffle_within(d: pd.DataFrame, group: list[str], rng: np.random.Generator) -> np.ndarray:
    """Shuffle paragraph labels inside each speech."""
    return d.groupby(group).french.transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()


def clustered_se(y: np.ndarray, x: np.ndarray, group: np.ndarray, controls: pd.DataFrame | None,
                 cluster: np.ndarray) -> tuple[float, float]:
    """(slope, cluster-robust SE) of y on x, with group fixed effects and controls."""
    z = pd.DataFrame({"y": y.astype(float), "x": x.astype(float)})
    if controls is not None:
        z = pd.concat([z, pd.get_dummies(controls.astype(str).reset_index(drop=True), dtype=float)], axis=1)
    z = z - z.groupby(group).transform("mean")
    yy, xx, w = z["y"].to_numpy(), z["x"].to_numpy(), z.drop(columns=["y", "x"]).to_numpy()
    if w.shape[1]:   # partial the controls out of both sides
        yy = yy - w @ np.linalg.lstsq(w, yy, rcond=None)[0]
        xx = xx - w @ np.linalg.lstsq(w, xx, rcond=None)[0]
    slope = (xx @ yy) / (xx @ xx)
    scores = pd.Series(xx * (yy - slope * xx)).groupby(cluster).sum().to_numpy()
    g = len(scores)
    return float(slope), float(np.sqrt(g / (g - 1) * (scores ** 2).sum()) / (xx @ xx))


def main() -> None:
    rng = np.random.default_rng(C.VALIDATION_SEED)
    d = analysis_population().sort_values([*SPEECH, "paragraph_seq"]).reset_index(drop=True)
    m = measure(d)
    d["french"] = (d.floor_language == "FR").astype(float)
    mixed = d.groupby(SPEECH).french.transform("nunique") == 2
    e, me = d[mixed].reset_index(drop=True), m[mixed].reset_index(drop=True)
    print(f"Same-MP design: {len(d):,} paragraphs, {int(d.french.sum()):,} in French, {d.speaker_id.nunique()} MPs")
    print(f"Same-speech design: {len(e):,} paragraphs in {e.groupby(SPEECH).ngroups:,} speeches that use both "
          f"languages, {e.speaker_id.nunique()} MPs")

    fake1 = shuffle_between_speeches(d, rng)
    fake2 = shuffle_within(e, SPEECH, rng)
    # The true labels are not used below this line.
    grp1 = d.groupby(["parliament", "speaker_id"]).ngroup().to_numpy()
    grp2 = e.groupby(SPEECH).ngroup().to_numpy()
    ctl = d[["order_of_business_clean", "session", "parliament"]]
    rows = []
    for q in OUTCOMES:
        y = m[q + "_en"].to_numpy()
        _, se1 = clustered_se(y, fake1, grp1, ctl, d.speaker_id.to_numpy())
        _, se2 = clustered_se(me[q + "_en"].to_numpy(), fake2, grp2, None, e.speaker_id.to_numpy())
        rows.append({"measure": q, "base_rate_pct": 100 * y.mean(),
                     "detectable_same_mp_points": 100 * MDE_FACTOR * se1,
                     "detectable_same_speech_points": 100 * MDE_FACTOR * se2})
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "outputs" / "power_blind.csv", index=False, float_format="%.3f")
    print("\nSmallest difference detectable 80% of the time (percentage points; labels shuffled)")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
