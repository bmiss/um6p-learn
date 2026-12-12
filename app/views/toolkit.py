"""Deterministic statistics toolkit: distributions, intervals and tests."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from app.shared import ask_tutor_to_interpret, fmt
from stats_engine import inference, probability

st.title("Statistics Toolkit")
st.caption("Calculations by SciPy. Use them to check your own work; the "
           "tutor can explain, but does not produce, these numbers.")


def parse_numbers(text):
    values = [v for v in text.replace(";", ",").replace("\n", ",").split(",")
              if v.strip()]
    return [float(v) for v in values]


def show(result, query, key):
    shown = {k: v for k, v in result.items()
             if not isinstance(v, (list, dict))}
    st.dataframe(pd.DataFrame({"Value": {k: fmt(v) for k, v in
                                         shown.items()}}),
                 width="stretch")
    ask_tutor_to_interpret("\n".join(f"{k}: {fmt(v)}" for k, v in
                                     shown.items()), query, key)


tabs = st.tabs(["Distributions", "Confidence intervals", "Hypothesis tests",
                "A/B test", "ANOVA", "Chi-square", "Bayes rule"])

with tabs[0]:
    dist = st.radio("Distribution", ["Binomial", "Poisson", "Normal"],
                    horizontal=True)
    try:
        if dist == "Binomial":
            c = st.columns(3)
            n = c[0].number_input("n (trials)", 1, 1000, 10)
            p = c[1].number_input("p (success probability)", 0.0, 1.0, 0.1)
            k = c[2].number_input("k", 0, int(n), min(1, int(n)))
            res = probability.binomial(int(n), float(p), int(k))
            xs = np.arange(0, int(n) + 1)
            ys = stats.binom.pmf(xs, n, p)
        elif dist == "Poisson":
            c = st.columns(2)
            rate = c[0].number_input("λ (rate)", 0.01, 500.0, 3.0)
            k = c[1].number_input("k", 0, 2000, 2)
            res = probability.poisson(float(rate), int(k))
            xs = np.arange(0, int(rate + 5 * np.sqrt(rate)) + 2)
            ys = stats.poisson.pmf(xs, rate)
        else:
            c = st.columns(4)
            mu = c[0].number_input("Mean", value=0.0)
            sd = c[1].number_input("Standard deviation", 0.0001, value=1.0)
            lo = c[2].text_input("Lower bound (blank = −∞)", "-1.96")
            hi = c[3].text_input("Upper bound (blank = +∞)", "1.96")
            res = probability.normal(mu, sd, float(lo) if lo.strip() else None,
                                     float(hi) if hi.strip() else None)
            xs = np.linspace(mu - 4 * sd, mu + 4 * sd, 300)
            ys = stats.norm.pdf(xs, mu, sd)
        fig = go.Figure(go.Bar(x=xs, y=ys) if dist != "Normal"
                        else go.Scatter(x=xs, y=ys, fill="tozeroy"))
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        show(res, f"{dist} distribution probability expectation variance",
             "dist")
    except ValueError as exc:
        st.error(str(exc))

with tabs[1]:
    kind = st.radio("Parameter", ["Mean (t-interval)", "Proportion"],
                    horizontal=True)
    conf = st.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99],
                            0.95)
    try:
        if kind.startswith("Mean"):
            c = st.columns(3)
            mean = c[0].number_input("Sample mean", value=50.0)
            sd = c[1].number_input("Sample sd", 0.0, value=10.0)
            n = c[2].number_input("n", 2, 10**7, 100)
            res = inference.mean_confidence_interval(
                confidence=conf, mean=mean, sd=sd, n=int(n))
        else:
            c = st.columns(2)
            n = c[1].number_input("n", 1, 10**8, 600)
            x = c[0].number_input("Successes", 0, int(n), min(240, int(n)))
            res = inference.proportion_confidence_interval(int(x), int(n),
                                                           conf)
        st.success(f"{conf:.0%} CI: [{res['lower']:.4f}, "
                   f"{res['upper']:.4f}]")
        show(res, "confidence interval interpretation margin of error",
             "ci")
    except ValueError as exc:
        st.error(str(exc))

with tabs[2]:
    test = st.radio("Test", ["One-sample t", "Two-sample t (Welch)"],
                    horizontal=True)
    alt = st.selectbox("Alternative hypothesis", inference.ALTERNATIVES)
    try:
        if test == "One-sample t":
            data = st.text_area("Data (comma-separated)",
                                "52, 48, 55, 51, 49, 53, 56, 50, 54, 52")
            mu0 = st.number_input("Null value μ₀", value=50.0)
            res = inference.one_sample_t_test(parse_numbers(data), mu0, alt)
        else:
            a = st.text_area("Group A", "12.1, 11.8, 13.0, 12.6, 12.9, 13.4")
            b = st.text_area("Group B", "11.2, 11.9, 11.5, 12.0, 11.4, 11.7")
            res = inference.two_sample_t_test(parse_numbers(a),
                                              parse_numbers(b), alt)
        show(res, "hypothesis test p-value t statistic significance level "
                  "Type I error", "ttest")
    except ValueError as exc:
        st.error(str(exc))

with tabs[3]:
    st.markdown("Compare conversion rates of variant A and control B.")
    c = st.columns(4)
    na = c[1].number_input("Visitors A", 1, 10**9, 5000)
    xa = c[0].number_input("Conversions A", 0, int(na), min(560, int(na)))
    nb = c[3].number_input("Visitors B", 1, 10**9, 5000)
    xb = c[2].number_input("Conversions B", 0, int(nb), min(500, int(nb)))
    alt = st.selectbox("Alternative", inference.ALTERNATIVES, key="ab_alt")
    try:
        res = inference.two_proportion_z_test(int(xa), int(na), int(xb),
                                              int(nb), alt)
        show(res, "A/B testing two proportions z-test practical "
                  "significance", "ab")
    except ValueError as exc:
        st.error(str(exc))
    with st.expander("Sample size planning"):
        c = st.columns(4)
        base = c[0].number_input("Baseline rate", 0.001, 0.999, 0.10)
        mde = c[1].number_input("Minimum detectable effect (absolute)",
                                -0.5, 0.5, 0.01, format="%.4f")
        alpha = c[2].number_input("α", 0.001, 0.2, 0.05)
        power = c[3].number_input("Power", 0.5, 0.999, 0.8)
        try:
            st.metric("Visitors needed per variant",
                      f"{inference.required_sample_size_proportions(base, mde, alpha, power):,}")
        except ValueError as exc:
            st.error(str(exc))

with tabs[4]:
    st.markdown("One group per line: `name: v1, v2, ...`")
    text = st.text_area("Groups", "North: 23, 25, 21, 27, 24\n"
                                  "South: 30, 28, 33, 29, 31\n"
                                  "East: 22, 26, 24, 23, 25")
    try:
        groups = {}
        for line in text.strip().splitlines():
            name, _, values = line.partition(":")
            if not values:
                raise ValueError(f"Missing ':' in line '{line}'")
            groups[name.strip()] = parse_numbers(values)
        res = inference.one_way_anova(groups)
        show(res, "ANOVA F-test between within sum of squares", "anova")
        st.write({"Group means": res["group_means"]})
    except ValueError as exc:
        st.error(str(exc))

with tabs[5]:
    st.markdown("Contingency table: one row per line, comma-separated counts.")
    text = st.text_area("Observed counts", "120, 90, 40\n80, 110, 60")
    try:
        table = [parse_numbers(r) for r in text.strip().splitlines()]
        if len({len(r) for r in table}) != 1:
            raise ValueError("All rows need the same number of columns")
        res = inference.chi_square_independence(table)
        if not res["expected_counts_ok"]:
            st.warning("Some expected counts are below 5; the chi-square "
                       "approximation may be poor.")
        show(res, "chi-square test of independence contingency table",
             "chi2")
    except ValueError as exc:
        st.error(str(exc))

with tabs[6]:
    c = st.columns(3)
    prior = c[0].number_input("P(A) prior", 0.0, 1.0, 0.02)
    sens = c[1].number_input("P(+ | A)", 0.0, 1.0, 0.90)
    fpr = c[2].number_input("P(+ | not A)", 0.0, 1.0, 0.05)
    try:
        show(probability.bayes(prior, sens, fpr),
             "Bayes rule conditional probability", "bayes")
    except ValueError as exc:
        st.error(str(exc))
