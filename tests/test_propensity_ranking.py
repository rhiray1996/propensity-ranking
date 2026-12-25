import numpy as np
import pandas as pd
import pytest

from propensity_ranking.data import add_period
from propensity_ranking.evaluate import curve, monthly_capture, pooled_capture, psi
from propensity_ranking.models import CANDIDATES, KNOWN_TOO_LATE, features
from propensity_ranking.select import select


def sample(periods, targets):
    return pd.DataFrame({"period": periods, "target": targets})


def test_year_moves_on_when_the_month_goes_back():
    df = add_period(pd.DataFrame({"month": ["may", "nov", "dec", "mar", "mar", "nov", "apr"]}))
    assert df["period"].tolist() == ["2008-05", "2008-11", "2008-12", "2009-03", "2009-03", "2009-11", "2010-04"]


def test_perfect_ranking_finds_every_sale():
    df = sample(["a"] * 10 + ["b"] * 10, ([1, 1] + [0] * 8) * 2)
    assert monthly_capture(df, df["target"].to_numpy(float), 0.2) == 1


def test_knowing_only_the_month_gives_no_credit_within_months():
    df = sample(["a"] * 1000 + ["b"] * 1000, [0] * 950 + [1] * 50 + [0, 1] * 500)
    score = (df["period"] == "b").to_numpy(float)
    assert pooled_capture(df, score, 0.5) > 0.9
    assert monthly_capture(df, score, 0.5) == pytest.approx(0.5, abs=0.06)


def test_ties_do_not_use_file_order():
    df = sample(["a"] * 2000, [1] * 1000 + [0] * 1000)
    assert monthly_capture(df, np.zeros(2000), 0.5) == pytest.approx(0.5, abs=0.05)


def test_curve_starts_at_zero_and_ends_with_everything():
    rng = np.random.default_rng(1)
    df = sample(["a"] * 37 + ["b"] * 63, rng.integers(0, 2, 100))
    calls, sales = curve(df, rng.random(100))
    assert (calls[0], sales[0]) == (0, 0)
    assert (calls[-1], sales[-1]) == (100, df["target"].sum())
    assert all(b >= a for a, b in zip(sales, sales[1:]))


def test_psi_is_zero_for_the_same_mix_and_grows_with_change():
    a = pd.Series(["x"] * 50 + ["y"] * 50)
    assert psi(a, a) == pytest.approx(0)
    assert psi(a, pd.Series(["x"] * 90 + ["y"] * 10)) > 0.25


def test_columns_known_too_late_are_never_model_inputs():
    row = {c: "no" for c in ["job", "marital", "education", "default", "housing", "loan", "contact", "day_of_week", "poutcome"]}
    row |= {"age": 40, "previous": 0, "pdays": 999, "duration": 500, "campaign": 3}
    row |= {c: 1.0 for c in ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]}
    x = features(pd.DataFrame([row]))
    assert not set(KNOWN_TOO_LATE) & set(x.columns)
    assert x.loc[0, "contacted_before"] == 0 and x.loc[0, "days_since_contact"] == 0


def test_selection_refuses_to_see_the_test_period():
    with pytest.raises(ValueError):
        select(sample(["2009-05", "2009-06"], [0, 1]))


def test_there_is_always_a_no_model_rule_to_beat():
    assert "Past buyers first (rule)" in CANDIDATES
