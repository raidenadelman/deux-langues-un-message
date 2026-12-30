"""Tests for the measures and the validation scoring.

Example sentences are invented for testing; they are not quotations from Hansard.
"""

import pandas as pd
import pytest

from src import config as C
from src.measures import attack, has, measure, normalise, pick_original, tone_rate
from src.validation import KEY, draw, kappa, human_rows, human_vs_list, precision_recall, wilson

# (measure, English, French, expected): each pair says the same thing in both languages.
PAIRS = [
    ("quebec", "Quebeckers expect better.", "Les Québécois méritent mieux.", True),
    ("quebec", "The Government of Quebec agrees.", "Le gouvernement du Québec est d'accord.", True),
    ("quebec", "The Bloc Québécois agrees.", "Le Bloc québécois est d'accord.", False),
    ("quebec", "A train from Quebec City.", "Un train qui part de Québec.", False),
    ("canadians", "Canadians are proud.", "Les Canadiens sont fiers.", True),
    ("canadians", "Canadian families are proud.", "Les familles canadiennes sont fières.", True),
    ("canadians", "Canada is a large country.", "Le Canada est un grand pays.", False),
    ("canadians", "The Canadian economy grew.", "L'économie canadienne a progressé.", False),
    ("provinces", "This is a provincial jurisdiction.", "C'est une compétence provinciale.", True),
    ("provinces", "We work with the provinces.", "Nous travaillons avec les provinces.", True),
    ("provinces", "I was born in that province.", "Je suis né dans cette province.", False),
    ("dollars", "It costs $3 million.", "Cela coûte 3 millions de dollars.", True),
    ("dollars", "It costs $3.", "Cela coûte 3 $.", True),
    ("dollars", "Three million people voted.", "Trois millions de personnes ont voté.", False),
    ("spending", "We are investing in housing.", "Nous investissons dans le logement.", True),
    ("spending", "The government funded this centre.", "Le gouvernement a financé ce centre.", True),
    ("spending", "The Minister of Finance spoke.", "Le ministre des Finances a parlé.", False),
    ("number", "We hired 130 judges.", "Nous avons embauché 130 juges.", True),
    ("number", "It rose by 3%.", "Cela a augmenté de 3 %.", True),
    ("number", "There are three reasons.", "Il y a trois raisons.", True),
    ("number", "In 2015 we passed Bill C-51.", "En 2015, nous avons adopté le projet de loi C-51.", False),
    ("number", "On June 11 we met.", "Le 11 juin, nous nous sommes rencontrés.", False),
    ("number", "Over the past four years.", "Au cours des quatre dernières années.", False),
    ("number", "Under section 12 of the act.", "En vertu de l'article 12 de la loi.", False),
]


@pytest.mark.parametrize("name,en,fr,expected", PAIRS)
def test_same_answer_in_both_languages(name, en, fr, expected):
    assert has(name, "EN", normalise(en)) == expected
    assert has(name, "FR", normalise(fr)) == expected


def test_normalise_handles_hansard_typography():
    assert normalise("l’année 3\u00a0%") == "l'année 3 %"
    assert normalise(None) == ""


def test_tone_rate_counts_negative_words_and_negations():
    assert tone_rate("EN", "This is a terrible failure") == pytest.approx(40)
    assert tone_rate("FR", "Ce n'est pas un échec terrible") == pytest.approx(50)
    assert tone_rate("EN", "We are proud of this") == 0
    assert tone_rate("EN", "") == 0


def test_negative_words_match_whole_words_only():
    assert tone_rate("EN", "The notable problem-solver minted coins") == 0
    assert tone_rate("FR", "Le passage est ouvert") == 0      # 'pas' inside 'passage'


def test_attack_depends_on_the_speakers_side():
    en, fr = "The Liberals have failed.", "Les libéraux ont échoué."
    for side, text in (("EN", en), ("FR", fr)):
        assert attack(side, text, "Conservative")
        assert not attack(side, text, "Liberal")              # own party
    assert attack("EN", "The previous government did not act.", "Liberal")
    assert not attack("EN", "The Liberals are here today.", "Conservative")   # named, not criticised
    assert not attack("EN", "The storm was terrible.", "Conservative")        # negative, no target


def test_measure_columns_and_original_side():
    df = pd.DataFrame({"text_en": ["Canadians agree.", "Quebec agrees."],
                       "text_fr": ["Les gens sont d'accord.", "Le Québec est d'accord."],
                       "party": ["Liberal", "NDP"], "floor_language": ["FR", "EN"]})
    m = measure(df)
    assert list(m.canadians_en) == [True, False] and list(m.canadians_fr) == [False, False]
    assert list(pick_original(m, df.floor_language, "canadians")) == [False, False]


# --- Validation arithmetic --------------------------------------------------------------

def test_precision_recall_by_hand():
    truth, found = pd.Series([1, 1, 1, 0, 0]), pd.Series([1, 1, 0, 1, 0])
    r = precision_recall(truth, found)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)


def test_kappa_and_wilson():
    a = pd.Series([1, 1, 0, 0])
    assert kappa(a, a) == 1 and kappa(a, pd.Series([1, 0, 1, 0])) == 0
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.490, abs=0.001) and hi == pytest.approx(0.943, abs=0.001)


def _population(n=800):
    return pd.DataFrame({"parliament": 42, "session": 1, "sitting": 1, "paragraph_seq": range(n),
                         "intervention_id": [str(i // 2) for i in range(n)], "n_words": 40,
                         "floor_language": ["EN" if (i // 2) % 2 else "FR" for i in range(n)]})


def test_samples_are_reproducible_and_do_not_overlap():
    a, b = draw(_population()), draw(_population())
    pd.testing.assert_frame_equal(a["test"], b["test"])
    assert len(a["tune"]) == 2 * C.N_TUNE_PER_LANGUAGE and len(a["test"]) == 2 * C.N_TEST_PER_LANGUAGE
    assert not set(a["tune"].paragraph_seq) & set(a["test"].paragraph_seq)
    own = human_rows(a["test"])
    assert set(own.id) <= set(a["test"].id) and len(own) == 2 * C.N_HUMAN_PER_LANGUAGE


def test_holdout_is_not_in_the_development_sample():
    assert not set(C.DEV_PARLIAMENTS) & set(C.HOLDOUT_PARLIAMENTS + C.LIVE_PARLIAMENTS)


# --- Blind power calculation ----------------------------------------------------------

def test_clustered_se_matches_statsmodels():
    import numpy as np
    import statsmodels.api as sm
    from src.power import clustered_se
    rng = np.random.default_rng(1)
    n, g = 600, 30
    group = np.repeat(np.arange(g), n // g)
    x = rng.integers(0, 2, n).astype(float)
    y = 0.3 * x + group * 0.1 + rng.normal(size=n)
    slope, se = clustered_se(y, x, group, None, group)
    dummies = (group[:, None] == np.arange(g)).astype(float)
    fit = sm.OLS(y, np.column_stack([x, dummies])).fit(cov_type="cluster", cov_kwds={"groups": group},
                                                      use_t=False)
    assert slope == pytest.approx(fit.params[0])
    # statsmodels adds a small (n-1)/(n-k) factor, left out here.
    assert se == pytest.approx(fit.bse[0] / np.sqrt((n - 1) / (n - g - 1)), rel=1e-6)


def test_shuffle_keeps_each_mps_labels():
    import numpy as np
    from src.power import shuffle_between_speeches
    d = pd.DataFrame({"parliament": 42, "session": 1, "sitting": 1, "speaker_id": [1, 1, 1, 2, 2],
                      "intervention_id": list("abcde"), "french": [1.0, 0, 0, 1, 1]})
    fake = shuffle_between_speeches(d, np.random.default_rng(0))
    assert sorted(fake[:3]) == [0, 0, 1] and list(fake[3:]) == [1, 1]


def test_human_check_scores_the_word_list_against_human_labels(tmp_path, monkeypatch):
    """Invented sheet: a found attack, a missed one, a false alarm, and an unfinished row."""
    monkeypatch.setattr("src.validation.VAL", tmp_path)
    pd.DataFrame({"id": list("abcd"), "attack": [1, 1, 0, 1], "done": [1, 1, 1, None]}).to_csv(tmp_path / "human_labels.csv")
    key = pd.DataFrame({"parliament": 42, "session": 1, "sitting": 1, "paragraph_seq": range(4),
                        "floor_language": ["EN", "EN", "FR", "FR"]})
    key.assign(id=list("abcd")).to_csv(tmp_path / "sample_key.csv", index=False)
    en = ["The Conservatives failed.", "They read some remarks.", "The Conservatives did not oppose this.", "x"]
    pop = key.assign(text_en=en, text_fr="x", party="Liberal")
    r = human_vs_list(pop).query("text == 'en' and spoken == 'all'").iloc[0]
    assert (r.n, r.yes_labels, r.found, r.correct) == (3, 2, 2, 1) and set(KEY) <= set(pop)
