"""Confidence intervals, hypothesis tests, ANOVA and chi-square (Lecture 02
and syllabus topics). All functions validate inputs and return plain dicts."""
import math

import numpy as np
from scipy import stats

ALTERNATIVES = ("two-sided", "less", "greater")


def _as_array(values, name, min_size=2):
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < min_size:
        raise ValueError(f"{name} needs at least {min_size} observations")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _check_level(confidence):
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")


def _check_alt(alternative):
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")


def mean_confidence_interval(values=None, confidence=0.95, *, mean=None,
                             sd=None, n=None):
    """t-interval for a mean, from raw data or from summary statistics."""
    _check_level(confidence)
    if values is not None:
        arr = _as_array(values, "values")
        mean, sd, n = float(arr.mean()), float(arr.std(ddof=1)), arr.size
    if mean is None or sd is None or n is None or n < 2 or sd < 0:
        raise ValueError("Provide data or valid mean, sd and n >= 2")
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf((1 + confidence) / 2, df=n - 1))
    return {"estimate": mean, "standard_error": se, "critical_value": t_crit,
            "df": n - 1, "margin_of_error": t_crit * se,
            "lower": mean - t_crit * se, "upper": mean + t_crit * se,
            "confidence": confidence, "n": n}


def proportion_confidence_interval(successes: int, n: int, confidence=0.95):
    """Wald interval (as in the course) plus the Wilson interval."""
    _check_level(confidence)
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Require 0 <= successes <= n and n > 0")
    p = successes / n
    z = float(stats.norm.ppf((1 + confidence) / 2))
    se = math.sqrt(p * (1 - p) / n)
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return {"estimate": p, "standard_error": se, "critical_value": z,
            "margin_of_error": z * se, "lower": p - z * se,
            "upper": p + z * se, "wilson_lower": centre - half,
            "wilson_upper": centre + half, "confidence": confidence, "n": n,
            "normal_approximation_ok": n * p >= 10 and n * (1 - p) >= 10}


def one_sample_t_test(values, mu0: float, alternative="two-sided"):
    _check_alt(alternative)
    arr = _as_array(values, "values")
    res = stats.ttest_1samp(arr, mu0, alternative=alternative)
    return {"test": "One-sample t-test", "statistic": float(res.statistic),
            "df": arr.size - 1, "p_value": float(res.pvalue),
            "mean": float(arr.mean()), "mu0": mu0,
            "alternative": alternative, "n": int(arr.size)}


def two_sample_t_test(a, b, alternative="two-sided", equal_var=False):
    """Welch t-test by default."""
    _check_alt(alternative)
    x, y = _as_array(a, "group A"), _as_array(b, "group B")
    res = stats.ttest_ind(x, y, equal_var=equal_var, alternative=alternative)
    return {"test": ("Pooled" if equal_var else "Welch") + " two-sample t-test",
            "statistic": float(res.statistic), "df": float(res.df),
            "p_value": float(res.pvalue),
            "mean_difference": float(x.mean() - y.mean()),
            "alternative": alternative, "n_a": int(x.size), "n_b": int(y.size)}


def two_proportion_z_test(successes_a: int, n_a: int, successes_b: int,
                          n_b: int, alternative="two-sided", confidence=0.95):
    """A/B test of conversion rates (Lecture 02). Difference is A - B."""
    _check_alt(alternative)
    _check_level(confidence)
    for s, n in [(successes_a, n_a), (successes_b, n_b)]:
        if n <= 0 or not 0 <= s <= n:
            raise ValueError("Require 0 <= successes <= n and n > 0")
    pa, pb = successes_a / n_a, successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se_pooled == 0:
        raise ValueError("Both groups have identical 0% or 100% rates")
    z = (pa - pb) / se_pooled
    if alternative == "two-sided":
        p_value = 2 * stats.norm.sf(abs(z))
    elif alternative == "greater":
        p_value = stats.norm.sf(z)
    else:
        p_value = stats.norm.cdf(z)
    se_diff = math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    zc = float(stats.norm.ppf((1 + confidence) / 2))
    return {"test": "Two-proportion z-test", "p_a": pa, "p_b": pb,
            "difference": pa - pb, "statistic": z, "p_value": float(p_value),
            "ci_lower": pa - pb - zc * se_diff,
            "ci_upper": pa - pb + zc * se_diff,
            "relative_lift": (pa - pb) / pb if pb > 0 else float("nan"),
            "alternative": alternative, "confidence": confidence}


def one_way_anova(groups: dict):
    """groups: {name: values}. Returns F test and the ANOVA decomposition."""
    if len(groups) < 2:
        raise ValueError("ANOVA needs at least two groups")
    arrays = {k: _as_array(v, f"group {k}") for k, v in groups.items()}
    allv = np.concatenate(list(arrays.values()))
    grand = allv.mean()
    ssb = sum(a.size * (a.mean() - grand) ** 2 for a in arrays.values())
    ssw = sum(((a - a.mean()) ** 2).sum() for a in arrays.values())
    k, n = len(arrays), allv.size
    res = stats.f_oneway(*arrays.values())
    return {"test": "One-way ANOVA", "statistic": float(res.statistic),
            "p_value": float(res.pvalue), "df_between": k - 1,
            "df_within": n - k, "ss_between": float(ssb),
            "ss_within": float(ssw), "eta_squared": float(ssb / (ssb + ssw)),
            "group_means": {g: float(a.mean()) for g, a in arrays.items()}}


def chi_square_independence(table):
    """Chi-square test of independence for a contingency table."""
    obs = np.asarray(table, dtype=float)
    if obs.ndim != 2 or min(obs.shape) < 2:
        raise ValueError("Need a two-way table with at least 2x2 cells")
    if np.any(obs < 0):
        raise ValueError("Counts must be non-negative")
    chi2, p, dof, expected = stats.chi2_contingency(obs, correction=False)
    return {"test": "Chi-square test of independence",
            "statistic": float(chi2), "p_value": float(p), "df": int(dof),
            "expected": expected.tolist(),
            "min_expected": float(expected.min()),
            "expected_counts_ok": bool(expected.min() >= 5)}


def required_sample_size_proportions(p_base: float, min_effect: float,
                                     alpha=0.05, power=0.8):
    """Per-group n to detect p_base -> p_base + min_effect (two-sided)."""
    p2 = p_base + min_effect
    if not (0 < p_base < 1 and 0 < p2 < 1) or min_effect == 0:
        raise ValueError("Invalid baseline or effect")
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    pbar = (p_base + p2) / 2
    n = ((za * math.sqrt(2 * pbar * (1 - pbar))
          + zb * math.sqrt(p_base * (1 - p_base) + p2 * (1 - p2))) ** 2
         / min_effect ** 2)
    return math.ceil(n)
