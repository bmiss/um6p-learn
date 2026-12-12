import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from stats_engine import inference, probability
from stats_engine.regression import (fit_linear_regression,
                                     fit_logistic_regression,
                                     variance_inflation_factors)
from stats_engine.simulation import advertising_dataset, simulate_linear


# --- regression ----------------------------------------------------------

def test_regression_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x1": rng.normal(size=2000), "x2": rng.normal(size=2000)})
    df["y"] = 3 + 2 * df.x1 - 1.5 * df.x2 + rng.normal(0, 0.5, 2000)
    res = fit_linear_regression(df, "y", ["x1", "x2"])
    assert res["coefficients"]["const"] == pytest.approx(3, abs=0.05)
    assert res["coefficients"]["x1"] == pytest.approx(2, abs=0.05)
    assert res["coefficients"]["x2"] == pytest.approx(-1.5, abs=0.05)
    ci = res["confidence_intervals"]["x1"]
    assert ci["lower"] < 2 < ci["upper"]
    assert 0.9 < res["r_squared"] <= 1


def test_regression_exact_fit_example():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2.1, 3.9, 6.2, 7.8, 10.1]})
    res = fit_linear_regression(df, "y", ["x"])
    slope, intercept, r, *_ = stats.linregress(df.x, df.y)
    assert res["coefficients"]["x"] == pytest.approx(slope)
    assert res["coefficients"]["const"] == pytest.approx(intercept)
    assert res["r_squared"] == pytest.approx(r ** 2)


def test_singular_design_rejected():
    df = pd.DataFrame({"x1": [1, 2, 3, 4, 5.0], "y": [1, 3, 2, 5, 4.0]})
    df["x2"] = 2 * df.x1
    with pytest.raises(ValueError, match="Singular"):
        fit_linear_regression(df, "y", ["x1", "x2"])


def test_missing_values_dropped_and_reported():
    df = simulate_linear(50, seed=3)
    df.loc[[0, 5, 9], "y"] = np.nan
    res = fit_linear_regression(df, "y", ["x"])
    assert res["observations"] == 47 and res["dropped_rows"] == 3


def test_insufficient_observations_and_bad_columns():
    with pytest.raises(ValueError, match="Insufficient"):
        fit_linear_regression(pd.DataFrame({"x": [1, 2], "y": [1, 2]}),
                              "y", ["x"])
    with pytest.raises(ValueError, match="Unknown"):
        fit_linear_regression(simulate_linear(10), "y", ["z"])
    df = advertising_dataset(30)
    with pytest.raises(ValueError, match="numeric"):
        fit_linear_regression(df, "sales", ["region"])


def test_vif_detects_collinearity():
    vif = variance_inflation_factors(advertising_dataset(), ["tv", "online"])
    assert all(v > 1 for v in vif.values())


def test_logistic_regression_odds_ratio():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 0.693 * x))))
    res = fit_logistic_regression(pd.DataFrame({"x": x, "y": y}), "y", ["x"])
    assert res["odds_ratios"]["x"] == pytest.approx(2.0, rel=0.1)
    with pytest.raises(ValueError, match="0/1"):
        fit_logistic_regression(pd.DataFrame({"x": x, "y": y + 1}), "y", ["x"])


# --- probability ---------------------------------------------------------

def test_probability_functions():
    assert probability.binomial(10, 0.1, 0)["P(X = k)"] == pytest.approx(0.9 ** 10)
    assert probability.poisson(3, 0)["P(X = k)"] == pytest.approx(math.exp(-3))
    assert probability.normal(0, 1, -1.96, 1.96)["probability"] == \
        pytest.approx(0.95, abs=1e-3)
    assert probability.bayes(0.02, 0.9, 0.05)["P(A | positive)"] == \
        pytest.approx(0.018 / 0.067)
    with pytest.raises(ValueError):
        probability.binomial(10, 1.5, 2)


# --- inference -----------------------------------------------------------

def test_mean_ci_matches_scipy():
    data = [52, 48, 55, 51, 49, 53, 56, 50, 54, 52]
    res = inference.mean_confidence_interval(data, 0.95)
    lo, hi = stats.t.interval(0.95, len(data) - 1, np.mean(data),
                              stats.sem(data))
    assert (res["lower"], res["upper"]) == pytest.approx((lo, hi))


def test_proportion_ci():
    res = inference.proportion_confidence_interval(240, 600)
    assert res["standard_error"] == pytest.approx(0.02)
    assert res["wilson_lower"] < 0.4 < res["wilson_upper"]


def test_t_tests_match_scipy():
    a, b = [12.1, 11.8, 13.0, 12.6], [11.2, 11.9, 11.5, 12.0]
    assert inference.one_sample_t_test(a, 12)["p_value"] == pytest.approx(
        stats.ttest_1samp(a, 12).pvalue)
    assert inference.two_sample_t_test(a, b)["p_value"] == pytest.approx(
        stats.ttest_ind(a, b, equal_var=False).pvalue)


def test_two_proportion_z_test():
    res = inference.two_proportion_z_test(560, 5000, 500, 5000)
    p = 1060 / 10000
    z = 0.012 / math.sqrt(p * (1 - p) * 2 / 5000)
    assert res["statistic"] == pytest.approx(z)
    assert res["p_value"] == pytest.approx(2 * stats.norm.sf(z))
    assert res["ci_lower"] < 0.012 < res["ci_upper"]


def test_anova_and_chi_square():
    groups = {"a": [23, 25, 21, 27, 24], "b": [30, 28, 33, 29, 31],
              "c": [22, 26, 24, 23, 25]}
    res = inference.one_way_anova(groups)
    assert res["p_value"] == pytest.approx(
        stats.f_oneway(*groups.values()).pvalue)
    assert 0 < res["eta_squared"] < 1
    chi = inference.chi_square_independence([[120, 90, 40], [80, 110, 60]])
    assert chi["df"] == 2 and chi["expected_counts_ok"]


def test_sample_size_reasonable():
    n = inference.required_sample_size_proportions(0.10, 0.02)
    assert 3500 < n < 4200  # standard textbook value ≈ 3,840


def test_invalid_inputs():
    with pytest.raises(ValueError):
        inference.mean_confidence_interval([1.0])
    with pytest.raises(ValueError):
        inference.one_sample_t_test([1, 2, 3], 0, alternative="bigger")
    with pytest.raises(ValueError):
        inference.chi_square_independence([[1, 2, 3]])
