"""Tests for the pre-registered models. All data here is invented."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.models import (check_first_opening, check_parliaments, fit, holm, load, p_equivalence, previous_speaker_language,
                        remove_fixed_effects, run, second_solver, verdict)


def _fake(n=3000, effect=0.0, seed=0):
    """Invented paragraphs: French is commoner under some headings, which also raise y."""
    rng = np.random.default_rng(seed)
    mp, heading = rng.integers(0, 25, n), rng.integers(0, 40, n)
    french = (rng.random(n) < 0.2 + 0.4 * (heading % 2)).astype(float)
    y = (rng.random(n) < 0.15 + 0.3 * (heading % 2) + 0.004 * mp + effect * french).astype(float)
    return y, french, mp, heading


def test_fit_equals_dummy_variable_regression():
    y, french, mp, heading = _fake(effect=0.1)
    r = fit(y, french, [mp, heading], mp)
    x = np.column_stack([french, pd.get_dummies(mp, dtype=float),
                         pd.get_dummies(heading, dtype=float, drop_first=True)])
    ols = sm.OLS(100 * y, x).fit()
    assert r["effect"] == pytest.approx(ols.params[0], abs=1e-6)
    # Clustered SE by hand from the dummy regression.
    bread = np.linalg.inv(x.T @ x)
    s = np.stack([(x[mp == g] * ols.resid[mp == g, None]).sum(0) for g in range(25)])
    assert r["se"] == pytest.approx(np.sqrt(25 / 24 * (bread @ s.T @ s @ bread)[0, 0]), rel=1e-6)


def test_heading_control_removes_a_fake_french_effect():
    y, french, mp, heading = _fake(n=20000)
    assert fit(y, french, [mp], mp)["effect"] > 5             # topic makes French look different
    r = fit(y, french, [mp, heading], mp)
    assert r["low"] < 0 < r["high"]


def test_fixed_effects_leave_zero_group_means():
    _, french, mp, heading = _fake()
    z = pd.Series(remove_fixed_effects(french, [mp, heading]))
    assert z.groupby(mp).mean().abs().max() < 1e-8 and z.groupby(heading).mean().abs().max() < 1e-8


def test_previous_speaker_ignores_own_paragraphs_and_resets_each_sitting():
    d = pd.DataFrame({"parliament": 42, "session": 1, "sitting": [1] * 5 + [2],
                      "paragraph_seq": [0, 1, 2, 3, 4, 0], "speaker_id": [1, 1, 2, 2, 1, 1],
                      "floor_language": ["EN", "FR", "EN", "EN", "FR", "FR"]})
    assert list(previous_speaker_language(d)) == ["none", "none", "FR", "FR", "EN", "none"]
    shuffled = d.sample(frac=1, random_state=1)
    assert list(previous_speaker_language(shuffled).sort_index()) == ["none", "none", "FR", "FR", "EN", "none"]


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def _r(effect, half):
    return {"effect": effect, "low": effect - half, "high": effect + half, "se": half / 2, "mps": 100}


@pytest.mark.parametrize("sign,p,main,fr,sp,expected", [
    (1, 0.001, _r(3, 1), _r(3, 1), _r(1, 2), "supported"),
    (1, 0.001, _r(3, 1), _r(-1, 1), _r(1, 2), "inconclusive"),              # French file disagrees
    (1, 0.001, _r(3, 1), _r(3, 1), _r(-1, 2), "inconclusive"),              # same speech disagrees
    (1, 0.001, _r(0.5, 0.2), _r(1, 1), _r(1, 1), "wrong: too small to matter"),   # significant but tiny
    (1, 0.001, _r(-3, 1), _r(-3, 1), _r(-1, 1), "wrong: opposite direction"),
    (-1, 0.001, _r(-3, 1), _r(-3, 1), _r(-1, 1), "supported"),
    (1, 0.3, _r(1, 2), _r(1, 2), _r(1, 2), "inconclusive"),
    (0, 0.001, _r(0.2, 0.5), _r(0.1, 0.5), _r(0, 1), "supported"),
    (0, 0.001, _r(0.2, 0.5), _r(0.8, 0.5), _r(0, 1), "inconclusive"),       # French file not inside
    (0, 1.0, _r(3, 1), _r(3, 1), _r(0, 1), "wrong"),
    (0, 0.5, _r(0.5, 1), _r(0, 0.5), _r(0, 1), "inconclusive"),
])
def test_decision_rules(sign, p, main, fr, sp, expected):
    assert verdict(sign, 1.0, p, main, fr, sp) == expected


def test_equivalence_p_agrees_with_the_interval():
    from scipy import stats
    for effect in (0.0, 0.9, 1.2, 1.9, -1.2):
        r = {"effect": effect, "se": 0.5, "mps": 60}
        half = stats.t.ppf(0.975, 59) * 0.5
        assert (p_equivalence(r, 2.0) < 0.05) == (effect - half > -2 and effect + half < 2)


def test_run_recovers_planted_effects():
    rng = np.random.default_rng(3)
    n = 40000
    d = pd.DataFrame({"speaker_id": rng.integers(0, 60, n), "speech": rng.integers(0, 8000, n)})
    d["speaker_id"] = d.speech % 60
    d["french"] = (rng.random(n) < 0.4).astype(float)
    d["mp_fe"], d["speech_fe"] = d.speaker_id, d.speech
    d["heading_fe"], d["order_of_business_clean"] = rng.integers(0, 50, n), "X"
    d["session_fe"], d["previous_language"] = "1", rng.choice(["EN", "FR"], n)
    for m, base, eff in (("quebec", .05, .04), ("canadians", .2, .05), ("provinces", .05, 0), ("attack", .2, 0)):
        hit = rng.random(n) < base + eff * d.french
        d[m + "_en"], d[m + "_fr"] = hit, hit
    out = run(d)
    got = out[out.version == "main"].set_index("hypothesis").rule_outcome
    assert got["H1"] == "supported" and got["H2"] == "wrong: opposite direction"
    assert got["H3"] == "wrong: too small to matter" and got["H4"] == "supported"


@pytest.mark.parametrize("parliaments", [(44,), (45,), (42, 44)])
def test_holdout_is_refused(parliaments):
    with pytest.raises(PermissionError):
        check_parliaments(parliaments)
    with pytest.raises(PermissionError):
        load(parliaments)


def test_opening_allows_only_the_44th():
    check_parliaments((44,), open_holdout=True)
    for wrong in [(45,), (44, 45), (42, 44)]:
        with pytest.raises(PermissionError):
            check_parliaments(wrong, open_holdout=True)


def test_holdout_cannot_be_run_twice(tmp_path):
    done = tmp_path / "models_holdout.csv"
    done.write_text("x")
    with pytest.raises(SystemExit, match="only once"):
        check_first_opening(done)


def test_second_solver_agrees():
    y, french, mp, heading = _fake(effect=0.1)
    assert second_solver(y, french, [mp, heading]) == pytest.approx(fit(y, french, [mp, heading], mp)["effect"], abs=1e-4)
