"""Probability calculations for the distributions taught in Lecture 01."""
import math

from scipy import stats


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def binomial(n: int, p: float, k: int):
    _require(isinstance(n, int) and n >= 1, "n must be a positive integer")
    _require(0 <= p <= 1, "p must lie in [0, 1]")
    _require(0 <= k <= n, "k must lie in [0, n]")
    dist = stats.binom(n, p)
    return {"distribution": f"Binomial(n={n}, p={p})",
            "P(X = k)": float(dist.pmf(k)),
            "P(X <= k)": float(dist.cdf(k)),
            "P(X >= k)": float(dist.sf(k - 1)),
            "mean": float(n * p),
            "variance": float(n * p * (1 - p)),
            "sd": math.sqrt(n * p * (1 - p))}


def poisson(rate: float, k: int):
    _require(rate > 0, "rate must be positive")
    _require(isinstance(k, int) and k >= 0, "k must be a non-negative integer")
    dist = stats.poisson(rate)
    return {"distribution": f"Poisson(lambda={rate})",
            "P(X = k)": float(dist.pmf(k)),
            "P(X <= k)": float(dist.cdf(k)),
            "P(X >= k)": float(dist.sf(k - 1)),
            "mean": float(rate),
            "variance": float(rate),
            "sd": math.sqrt(rate)}


def normal(mean: float, sd: float, lower: float | None = None,
           upper: float | None = None):
    """P(lower < X < upper); omit a bound for a one-sided probability."""
    _require(sd > 0, "sd must be positive")
    _require(lower is None or upper is None or lower <= upper,
             "lower must not exceed upper")
    dist = stats.norm(mean, sd)
    lo = dist.cdf(lower) if lower is not None else 0.0
    hi = dist.cdf(upper) if upper is not None else 1.0
    out = {"distribution": f"Normal(mean={mean}, sd={sd})",
           "probability": float(hi - lo)}
    if lower is not None:
        out["z_lower"] = (lower - mean) / sd
    if upper is not None:
        out["z_upper"] = (upper - mean) / sd
    return out


def normal_quantile(mean: float, sd: float, prob: float):
    _require(sd > 0, "sd must be positive")
    _require(0 < prob < 1, "prob must lie in (0, 1)")
    return float(stats.norm(mean, sd).ppf(prob))


def bayes(prior: float, sensitivity: float, false_positive_rate: float):
    """P(A | positive) from P(A), P(+|A) and P(+|not A)."""
    for name, value in [("prior", prior), ("sensitivity", sensitivity),
                        ("false_positive_rate", false_positive_rate)]:
        _require(0 <= value <= 1, f"{name} must lie in [0, 1]")
    evidence = sensitivity * prior + false_positive_rate * (1 - prior)
    _require(evidence > 0, "P(positive) is zero")
    return {"P(positive)": evidence,
            "P(A | positive)": sensitivity * prior / evidence}
