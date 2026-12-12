"""Deterministic regression (guide section 12).

Statistical libraries, not the language model, compute coefficients and
p-values. The tutor only explains these outputs.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm


def _check_finite(values: dict):
    for name, value in values.items():
        if not np.isfinite(value):
            raise ValueError(f"Non-finite result for {name}")


def _prepare(data, target, features):
    if not features:
        raise ValueError("At least one feature is required")
    missing = [c for c in [target] + features if c not in data.columns]
    if missing:
        raise ValueError(f"Unknown columns: {missing}")
    clean = data[[target] + features].dropna()
    X = sm.add_constant(clean[features], has_constant="add")
    try:
        X = X.astype(float)
        y = clean[target].astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Target and features must be numeric "
                         "(encode categorical variables as dummies)") from exc
    if len(y) <= X.shape[1]:
        raise ValueError("Insufficient observations")
    if np.linalg.matrix_rank(X.to_numpy(dtype=float)) < X.shape[1]:
        raise ValueError("Singular regression design")
    return clean, X, y


def fit_linear_regression(data: pd.DataFrame, target: str,
                          features: list[str]):
    clean, X, y = _prepare(data, target, features)
    model = sm.OLS(y, X).fit()
    intervals = model.conf_int()
    result = {
        "coefficients": model.params.to_dict(),
        "p_values": model.pvalues.to_dict(),
        "standard_errors": model.bse.to_dict(),
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "f_statistic": float(model.fvalue),
        "f_p_value": float(model.f_pvalue),
        "residual_std_error": float(np.sqrt(model.scale)),
        "confidence_intervals": {
            name: {"lower": float(intervals.loc[name, 0]),
                   "upper": float(intervals.loc[name, 1])}
            for name in intervals.index},
        "observations": int(model.nobs),
        "dropped_rows": int(len(data) - len(clean)),
        "summary": model.summary().as_text()}
    _check_finite({**result["coefficients"],
                   "r_squared": result["r_squared"]})
    return result


def variance_inflation_factors(data: pd.DataFrame, features: list[str]):
    """VIF for each feature (multicollinearity diagnostic, Lecture 04)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = sm.add_constant(data[features].dropna().astype(float),
                        has_constant="add")
    return {name: float(variance_inflation_factor(X.to_numpy(), i))
            for i, name in enumerate(X.columns) if name != "const"}


def fit_logistic_regression(data: pd.DataFrame, target: str,
                            features: list[str]):
    """Binary logistic regression with odds ratios (Lecture 05)."""
    clean, X, y = _prepare(data, target, features)
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("Target must be coded 0/1")
    try:
        model = sm.Logit(y, X).fit(disp=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Logistic fit failed (perfect separation?)") from exc
    params = model.params
    intervals = model.conf_int()
    result = {
        "coefficients": params.to_dict(),
        "odds_ratios": np.exp(params).to_dict(),
        "p_values": model.pvalues.to_dict(),
        "standard_errors": model.bse.to_dict(),
        "confidence_intervals": {
            name: {"lower": float(intervals.loc[name, 0]),
                   "upper": float(intervals.loc[name, 1])}
            for name in intervals.index},
        "pseudo_r_squared": float(model.prsquared),
        "log_likelihood": float(model.llf),
        "aic": float(model.aic),
        "observations": int(model.nobs),
        "summary": model.summary().as_text()}
    _check_finite(result["coefficients"])
    return result
