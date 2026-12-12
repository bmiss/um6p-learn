"""Synthetic data for the interactive laboratories (no real student data)."""
import numpy as np
import pandas as pd


def simulate_linear(n=100, intercept=10.0, slope=2.0, noise=5.0,
                    x_min=0.0, x_max=20.0, seed=0):
    """y = intercept + slope * x + e,  e ~ N(0, noise^2)."""
    if n < 3:
        raise ValueError("n must be at least 3")
    if noise < 0:
        raise ValueError("noise must be non-negative")
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, n)
    y = intercept + slope * x + rng.normal(0, noise, n)
    return pd.DataFrame({"x": x, "y": y})


def advertising_dataset(n=200, seed=42):
    """Synthetic marketing data: sales vs TV, online spend and region."""
    rng = np.random.default_rng(seed)
    tv = rng.uniform(0, 100, n)
    online = 0.4 * tv + rng.uniform(0, 60, n)  # correlated predictors
    region = rng.choice(["North", "South", "East"], n)
    bonus = pd.Series(region).map({"North": 0, "South": 4, "East": -2})
    sales = 5 + 0.12 * tv + 0.25 * online + bonus.to_numpy() + rng.normal(0, 3, n)
    return pd.DataFrame({"sales": sales.round(2), "tv": tv.round(2),
                         "online": online.round(2), "region": region})


def sampling_distribution(population="Exponential", sample_size=30,
                          n_samples=2000, seed=0):
    """Means of repeated samples, for the Central Limit Theorem lab."""
    rng = np.random.default_rng(seed)
    draw = {
        "Normal": lambda s: rng.normal(50, 10, s),
        "Uniform": lambda s: rng.uniform(0, 100, s),
        "Exponential": lambda s: rng.exponential(10, s),
        "Bernoulli (p=0.2)": lambda s: rng.binomial(1, 0.2, s).astype(float),
    }[population]
    means = draw((n_samples, sample_size)).mean(axis=1)
    return draw(20000), means
