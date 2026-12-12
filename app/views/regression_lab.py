"""Interactive regression laboratory (guide section 12, V0.2)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.shared import ask_tutor_to_interpret, fmt
from stats_engine.regression import (fit_linear_regression,
                                     variance_inflation_factors)
from stats_engine.simulation import advertising_dataset, simulate_linear

st.title("Regression Lab")
st.caption("All numbers are computed by statsmodels, not by the language "
           "model. Data are simulated.")


def coefficient_table(res):
    return pd.DataFrame({
        "Estimate": res["coefficients"],
        "Std. error": res["standard_errors"],
        "p-value": res["p_values"],
        "CI lower (95%)": {k: v["lower"]
                           for k, v in res["confidence_intervals"].items()},
        "CI upper (95%)": {k: v["upper"]
                           for k, v in res["confidence_intervals"].items()},
    })


def results_text(res):
    lines = [f"Observations: {res['observations']}",
             f"R-squared: {res['r_squared']:.4f}",
             f"Adjusted R-squared: {res['adjusted_r_squared']:.4f}",
             f"F-statistic: {res['f_statistic']:.3f} "
             f"(p = {fmt(res['f_p_value'])})"]
    for name, est in res["coefficients"].items():
        ci = res["confidence_intervals"][name]
        lines.append(f"{name}: estimate {est:.4f}, SE "
                     f"{res['standard_errors'][name]:.4f}, p = "
                     f"{fmt(res['p_values'][name])}, 95% CI "
                     f"[{ci['lower']:.4f}, {ci['upper']:.4f}]")
    return "\n".join(lines)


simple_tab, data_tab = st.tabs(["Simple regression simulator",
                                "Multiple regression on a dataset"])

with simple_tab:
    controls, plot = st.columns([1, 2.4])
    with controls:
        n = st.slider("Sample size n", 5, 1000, 100, step=5)
        slope = st.slider("True slope β₁", -5.0, 5.0, 2.0, 0.1)
        intercept = st.slider("True intercept β₀", -20.0, 20.0, 10.0, 0.5)
        noise = st.slider("Noise σ (sd of errors)", 0.5, 30.0, 5.0, 0.5)
        seed = st.number_input("Random seed", 0, 10_000, 0)
    data = simulate_linear(n, intercept, slope, noise, seed=int(seed))
    try:
        res = fit_linear_regression(data, "y", ["x"])
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    b0, b1 = res["coefficients"]["const"], res["coefficients"]["x"]
    grid = np.linspace(data.x.min(), data.x.max(), 50)
    with plot:
        fig = go.Figure()
        fig.add_scatter(x=data.x, y=data.y, mode="markers", name="Data",
                        marker=dict(size=6, opacity=0.6))
        fig.add_scatter(x=grid, y=b0 + b1 * grid, mode="lines",
                        name=f"Fitted: ŷ = {b0:.2f} + {b1:.2f}x")
        fig.add_scatter(x=grid, y=intercept + slope * grid, mode="lines",
                        name="True line", line=dict(dash="dash"))
        fig.update_layout(height=430, margin=dict(t=20, b=10),
                          xaxis_title="x", yaxis_title="y",
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
    m = st.columns(4)
    m[0].metric("R²", f"{res['r_squared']:.3f}")
    m[1].metric("Estimated slope", f"{b1:.3f}", f"{b1 - slope:+.3f} vs true")
    m[2].metric("SE of slope", f"{res['standard_errors']['x']:.3f}")
    m[3].metric("p-value (slope)", fmt(res["p_values"]["x"], 3))
    st.markdown("**Explore:** increase the noise and watch R² fall while "
                "the slope estimate stays unbiased; increase n and watch "
                "the standard error shrink like 1/√n; set the slope to 0 "
                "and see how often p < 0.05 by changing the seed.")
    st.dataframe(coefficient_table(res).style.format("{:.4f}"))
    with st.expander("Full statsmodels summary"):
        st.code(res["summary"])
    ask_tutor_to_interpret(
        results_text(res),
        "interpretation of regression slope standard error R-squared "
        "p-value confidence interval", key="interpret_simple")

with data_tab:
    source = st.radio("Dataset", ["Synthetic advertising data",
                                  "Upload a CSV"], horizontal=True)
    if source == "Upload a CSV":
        upload = st.file_uploader("CSV file (numeric or categorical "
                                  "columns)", type="csv")
        if upload is None:
            st.stop()
        try:
            df = pd.read_csv(upload)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            st.stop()
    else:
        df = advertising_dataset()
    st.dataframe(df.head(10))
    numeric_cols = df.select_dtypes("number").columns.tolist()
    if not numeric_cols:
        st.error("The dataset needs at least one numeric column.")
        st.stop()
    target = st.selectbox("Response (y)", numeric_cols)
    candidates = [c for c in df.columns if c != target]
    features = st.multiselect("Predictors", candidates,
                              default=candidates[:min(3, len(candidates))])
    if not features:
        st.info("Select at least one predictor.")
        st.stop()
    categorical = [c for c in features
                   if not pd.api.types.is_numeric_dtype(df[c])]
    design = pd.get_dummies(df[[target] + features], columns=categorical,
                            drop_first=True, dtype=float)
    design_features = [c for c in design.columns if c != target]
    if categorical:
        st.caption("Categorical predictors encoded as dummies; reference "
                   "categories: " + ", ".join(
                       f"{c} = {sorted(df[c].dropna().astype(str).unique())[0]}"
                       for c in categorical))
    try:
        res = fit_linear_regression(design, target, design_features)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    m = st.columns(4)
    m[0].metric("R²", f"{res['r_squared']:.3f}")
    m[1].metric("Adjusted R²", f"{res['adjusted_r_squared']:.3f}")
    m[2].metric("F-test p-value", fmt(res["f_p_value"], 3))
    m[3].metric("Observations", res["observations"],
                f"-{res['dropped_rows']} with missing values"
                if res["dropped_rows"] else None, delta_color="off")
    st.dataframe(coefficient_table(res).style.format("{:.4f}"))
    left, right = st.columns(2)
    clean = design.dropna()
    fitted = sum(res["coefficients"][k] * (clean[k] if k != "const" else 1)
                 for k in res["coefficients"])
    with left:
        fig = px.scatter(x=fitted, y=clean[target] - fitted,
                         labels={"x": "Fitted values", "y": "Residuals"},
                         title="Residuals vs fitted")
        fig.add_hline(y=0, line_dash="dash")
        st.plotly_chart(fig, width="stretch")
    with right:
        if len(design_features) >= 2:
            vif = variance_inflation_factors(design, design_features)
            st.markdown("**Variance inflation factors**")
            st.dataframe(pd.Series(vif, name="VIF").to_frame()
                         .style.format("{:.2f}"))
            st.caption("VIF above about 5–10 signals multicollinearity.")
    with st.expander("Full statsmodels summary"):
        st.code(res["summary"])
    ask_tutor_to_interpret(
        results_text(res),
        "multiple regression partial effects dummy variables adjusted "
        "R-squared F-test multicollinearity", key="interpret_multiple")
