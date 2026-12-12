"""tsne_101 — interactive debunk.

Four panels: a live embedding with the planted truth alongside, the distortion meters,
a perplexity/seed explorer, and a t-SNE / PCA / UMAP comparison. Run with ``make run``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from src.datasets import make_distance_scenario, make_no_cluster, make_size_scenario
from src.evaluation import (
    distance_preservation,
    embed_pca,
    embed_tsne,
    embed_umap,
    measure_distance_distortion,
    measure_size_distortion,
    umap_available,
)
from src.visualisation import apply_theme, grouped_bars, scatter_embedding

apply_theme()

st.set_page_config(page_title="t-SNE 101", layout="wide")
st.title("t-SNE 101 — your favourite plot is lying to you about distance")
st.caption(
    "t-SNE preserves local neighbourhoods and discards global structure by design. "
    "Cluster size, between-cluster distance and the number of blobs are not findings."
)


@st.cache_data(show_spinner=False)
def _build(scenario: str):
    if scenario == "SIZE (huge/loose vs tiny/tight)":
        return make_size_scenario()
    if scenario == "DISTANCE (unequal separations)":
        return make_distance_scenario()
    return make_no_cluster()


@st.cache_data(show_spinner=True)
def _tsne(scenario: str, perplexity: float, seed: int):
    data = _build(scenario)
    return embed_tsne(data.X, perplexity=perplexity, seed=seed)


scenario = st.sidebar.selectbox(
    "Planted scenario",
    [
        "SIZE (huge/loose vs tiny/tight)",
        "DISTANCE (unequal separations)",
        "NO CLUSTERS (one smooth blob)",
    ],
)
perplexity = st.sidebar.slider("Perplexity", 5.0, 100.0, 30.0, step=5.0)
seed = st.sidebar.slider("Random seed", 0, 20, 0, step=1)

data = _build(scenario)
embedding = _tsne(scenario, perplexity, seed)

tab_live, tab_meters, tab_sweep, tab_compare = st.tabs(
    ["Live embedding", "Distortion meters", "Perplexity & seed", "Method compare"]
)

with tab_live:
    st.subheader("The plot, and the truth you planted")
    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        scatter_embedding(ax, embedding, data.labels, data.names, title="t-SNE embedding")
        st.pyplot(fig)
    with col_b:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        scatter_embedding(
            ax, embed_pca(data.X), data.labels, data.names, title="PCA (keeps global structure)"
        )
        st.pyplot(fig)
    if data.n_clusters > 1:
        st.write(
            "**True spread (radius) per cluster** — what the plot should, but will not, reflect:"
        )
        st.write(
            {name: round(r, 2) for name, r in zip(data.names, data.true_radii(), strict=True)}
        )

with tab_meters:
    if data.n_clusters < 2:
        st.info("The meters need planted clusters — pick the SIZE or DISTANCE scenario.")
    else:
        size = measure_size_distortion(data, embedding)
        dist = measure_distance_distortion(data, embedding)
        c1, c2, c3 = st.columns(3)
        c1.metric("Size CV (true)", f"{size.cv_true:.2f}")
        c2.metric("Size CV (plotted)", f"{size.cv_plot:.2f}", f"{size.cv_ratio:.0%} of true")
        c3.metric("Distance corr. (true vs plotted)", f"{dist.pearson:.2f}")
        fig, ax = plt.subplots(figsize=(7, 4))
        grouped_bars(
            ax,
            list(data.names),
            {
                "true (normalised)": size.true_radii / size.true_radii.max(),
                "plotted (normalised)": size.plotted_radii / size.plotted_radii.max(),
            },
            ylabel="cluster radius (normalised)",
            title="Size is a lie: true spread vs plotted spread",
        )
        st.pyplot(fig)

with tab_sweep:
    st.subheader("Move the sliders in the sidebar — there is no single plot")
    cols = st.columns(3)
    for col, pp in zip(cols, [5.0, 30.0, 100.0], strict=True):
        with col:
            fig, ax = plt.subplots(figsize=(4.2, 4.2))
            scatter_embedding(
                ax,
                _tsne(scenario, pp, seed),
                data.labels,
                data.names,
                title=f"perplexity = {pp:.0f}",
                show_legend=False,
            )
            st.pyplot(fig)

with tab_compare:
    st.subheader("What each method preserves")
    methods = {"t-SNE": embedding, "PCA": embed_pca(data.X)}
    if umap_available():
        methods["UMAP"] = embed_umap(data.X, seed=seed)
    else:
        st.caption("Install the `umap` extra for the UMAP panel.")
    cols = st.columns(len(methods))
    for col, (name, emb) in zip(cols, methods.items(), strict=True):
        with col:
            fig, ax = plt.subplots(figsize=(4.4, 4.4))
            scatter_embedding(ax, emb, data.labels, data.names, title=name, show_legend=False)
            st.pyplot(fig)
            st.metric(f"{name}: global distance kept", f"{distance_preservation(data.X, emb):.2f}")
