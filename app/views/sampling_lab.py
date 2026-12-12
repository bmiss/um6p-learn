"""Central Limit Theorem laboratory."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from stats_engine.simulation import sampling_distribution

st.title("Sampling & Central Limit Theorem Lab")
st.caption("Draw many samples from a population and look at the "
           "distribution of their means.")

c = st.columns(4)
population = c[0].selectbox("Population", ["Exponential", "Uniform",
                                           "Bernoulli (p=0.2)", "Normal"])
size = c[1].slider("Sample size n", 1, 200, 30)
reps = c[2].select_slider("Number of samples", [200, 500, 1000, 2000, 5000],
                          2000)
seed = c[3].number_input("Seed", 0, 10_000, 0)

pop, means = sampling_distribution(population, size, reps, int(seed))
left, right = st.columns(2)
with left:
    fig = go.Figure(go.Histogram(x=pop, nbinsx=60, histnorm="probability density"))
    fig.update_layout(title="Population", height=360, margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
with right:
    se = pop.std() / np.sqrt(size)
    grid = np.linspace(means.min(), means.max(), 200)
    fig = go.Figure(go.Histogram(x=means, nbinsx=50,
                                 histnorm="probability density",
                                 name="Sample means"))
    fig.add_scatter(x=grid, y=stats.norm.pdf(grid, pop.mean(), se),
                    name="Normal(μ, σ/√n)", mode="lines")
    fig.update_layout(title="Sampling distribution of the mean", height=360,
                      margin=dict(t=40), showlegend=False)
    st.plotly_chart(fig, width="stretch")

m = st.columns(3)
m[0].metric("Population mean μ", f"{pop.mean():.3f}")
m[1].metric("Theoretical SE σ/√n", f"{se:.3f}")
m[2].metric("Observed sd of sample means", f"{means.std(ddof=1):.3f}")
st.markdown("Start with n = 1 on a skewed population and increase n: the "
            "distribution of sample means becomes approximately normal and "
            "its spread shrinks like 1/√n.")
