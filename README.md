# t-SNE 101 — Your Favourite Plot Is Lying to You About Distance

A hands-on, from-scratch build of the most beautiful and most **misread** plot in data science.
You implement t-SNE in numpy, watch clean clusters form, and then — using data whose truth you
*planted* — prove that almost everything people confidently read off these plots is false: the
**size** of a cluster means nothing, the **distance** between clusters means nothing, the **number**
of blobs means nothing, and the same data run twice gives a different picture. The one thing t-SNE
reliably keeps is *who your near neighbours are*. It is a wonderful **neighbour-finder** and a
terrible **map** — and here that is measured, not asserted.

All pure numpy + scikit-learn, CPU-only, runs in a 2-CPU / 8 GB GitHub Codespace. No GPU, no keys.

![t-SNE of handwritten digits](outputs/figures/01_digits_tsne.png)

*The seduction: t-SNE of 1,797 handwritten digits — ten clean, confident islands. Trustworthy about
neighbours, not about anything else.*

---

## The one-sentence version

> t-SNE optimises a **local** objective (KL divergence between high-dim and low-dim neighbour
> affinities) and is free to place well-separated clusters anywhere. Global structure is not lost by
> accident — it was never in the objective.

In our from-scratch run, **69% of the high-dimensional affinity matrix is effectively zero**: t-SNE
only ever "sees" each point's local neighbourhood.

## What people read off a t-SNE plot — and what's actually true

| The reading | Verdict | Measured against planted truth |
|---|---|---|
| "Big blob = large / diverse group" | ❌ **false** | True radii differ **13×** (CV 0.80); plotted radii differ by **~1%** (CV 0.01). The tiny-tight cluster is plotted at **101%** of the huge one's size. |
| "Far-apart blobs = very different" | ❌ **false** | True vs plotted between-cluster distance correlate at only **r = 0.22**; the planted-*closest* pair lands at opposite ends of the plot. |
| "N blobs = N real clusters" | ❌ **false** | A single smooth Gaussian (no clusters) is shattered into spurious clumps; k-means then "finds" clusters with a positive silhouette (0.39). |
| "There is one t-SNE plot" | ❌ **false** | Change perplexity 5→120 and the apparent cluster count slides **6 → 3**; reroll the seed and the islands move (Procrustes disparity up to **0.67**). |
| "Who is near whom" | ✅ **true** | Trustworthiness **0.98–1.00** — local neighbourhoods genuinely survive and are genuinely useful. |

## See it

| Size is a lie | Distance is a lie | What each method preserves |
|---|---|---|
| ![size](outputs/figures/03_size_bars.png) | ![distance](outputs/figures/04_distance_flip.png) | ![preserve](outputs/figures/06_preservation_summary.png) |
| True spread varies hugely; plotted spread is flat. | Planted-closest pair (solid line) plotted farthest apart. | t-SNE/UMAP keep local, PCA keeps global — pick your corner. |

---

## The notebooks

Run top to bottom; each finishes in well under 4 minutes on 2 CPUs.

| # | Notebook | What it shows (measured) |
|---|---|---|
| 01 | [The Beautiful Plot](notebooks/01_the_beautiful_plot.ipynb) | The seduction, honestly — gorgeous clusters on synthetic and real (digits) data; poses the question. |
| 02 | [t-SNE From Scratch](notebooks/02_tsne_from_scratch.ipynb) | Affinities, Student-t kernel, KL objective + gradient, optimiser; matches sklearn qualitatively (0.46s, 180 pts); points to where global structure dies. |
| 03 | [Size Is a Lie](notebooks/03_size_is_a_lie.ipynb) | Equal counts, 13× spread difference → plotted sizes identical (CV 0.80 → 0.01). |
| 04 | [Distance Is a Lie](notebooks/04_distance_is_a_lie.ipynb) | Plotted vs true distance r = 0.22; the near/far ranking flips; blobs invented from a no-cluster control. |
| 05 | [Perplexity and the Seed](notebooks/05_perplexity_and_the_seed.ipynb) | One dataset, many plots; apparent clusters slide 6 → 3; seed reshuffles the layout. |
| 06 | [What It Actually Preserves](notebooks/06_what_it_actually_preserves.ipynb) | Trustworthiness high (local survives); the local-vs-global trade-off vs PCA/UMAP; honest-presentation rules. |

Every figure is saved to [`outputs/figures/`](outputs/figures) (16 PNGs) and every number to
[`outputs/data/`](outputs/data) (one JSON per notebook).

## Quickstart

```bash
make setup      # install uv if needed, uv sync --all-extras, register the Jupyter kernel
make test       # 12 tests: the distortions are ASSERTED against planted truth
make notebooks  # execute all six notebooks in place (refreshes outputs/)
make run        # the Streamlit app: plant clusters, slide perplexity, compare methods
make ci         # sync + lint (ruff + ty) + test
```

## How it's built

**Everything is from scratch** in [`src/tsne/`](src/tsne): the perplexity-calibrated Gaussian
affinities `P`, the Student-t low-dim affinities `Q`, the KL objective and its gradient, and gradient
descent with momentum + early exaggeration. scikit-learn's t-SNE is used only as a reference and where
scale helps. The [planted-truth generators](src/datasets/synthetic.py) know every cluster's size and
separation, and the [distortion meters](src/evaluation) turn folklore into numbers (size, distance,
neighbourhood trustworthiness, and stability across perplexity + seed).

**Stack:** Python 3.11+, numpy, scipy, scikit-learn, pandas, matplotlib, plotly, streamlit, pydantic
(+ optional `umap-learn`). Managed with `uv`. CPU-only; `N` is kept to hundreds–low thousands so the
from-scratch version is fast. All knobs live in [`config/settings.yaml`](config/settings.yaml).

```
src/tsne/         affinities · lowdim · objective · optimise   (numpy, from scratch)
src/datasets/     synthetic planted-truth generators + controls
src/evaluation/   size / distance / neighbourhood / stability / comparison meters
src/visualisation.py   one readable, colourblind-safe (Okabe-Ito) style
notebooks/ 01–06 · app/streamlit_app.py · tests/ · outputs/{figures,data}/
```

## Related projects

Part of the [Dima806](https://github.com/Dima806) "101 / arena" series — built from scratch, on CPU,
on data whose truth is known:

- **[dim_reduction_arena](https://github.com/Dima806/dim_reduction_arena)** — the direct sibling: PCA,
  kernel PCA, t-SNE, UMAP, MDS and random projection compared head-to-head on data with known structure.
- **[curse_of_dimensionality_101](https://github.com/Dima806/curse_of_dimensionality_101)** — why
  distance stops meaning anything as dimensions grow, and why we must project at all.
- **[embeddings_101](https://github.com/Dima806/embeddings_101)** — the high-dimensional vectors people
  most often visualise with t-SNE, from word co-occurrence up to word2vec and a sentence encoder.
- **[vector_search_101](https://github.com/Dima806/vector_search_101)** — approximate nearest-neighbour
  search, the engine that uses those embeddings instead of looking at them.
- **[distance_arena](https://github.com/Dima806/distance_arena)** — eight distance and similarity
  measures compared across kNN, clustering and retrieval (the "distance is a lie" theme, generalised).
- **[clustering_arena](https://github.com/Dima806/clustering_arena)** — clustering algorithms head-to-head
  (the finding a t-SNE plot *looks* like but cannot deliver).

## References

- van der Maaten & Hinton (2008), *Visualizing Data using t-SNE*, JMLR.
- Hinton & Roweis (2003), *Stochastic Neighbor Embedding*, NeurIPS.
- Wattenberg, Viégas & Johnson (2016), *How to Use t-SNE Effectively*, Distill.
- McInnes, Healy & Melville (2018), *UMAP*, arXiv:1802.03426.
- Kobak & Berens (2019), *The Art of Using t-SNE for Single-Cell Transcriptomics*, Nat. Commun.
- Chari & Pachter (2023), *The Specious Art of Single-Cell Genomics*, PLOS Comput. Biol.

## License

Apache-2.0 — see [LICENSE](LICENSE).
