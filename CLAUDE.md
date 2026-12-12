# CLAUDE.md — tsne_101

> **t-SNE from scratch + a planted-truth DEBUNK of how people read it.**
> 6 notebooks · 1 Streamlit app · a `src/` library, all on a 2-CPU / 8 GB Codespace, no GPU.

**Thesis.** t-SNE preserves **local neighborhoods** and throws away **global structure BY DESIGN**
(the KL objective only rewards matching *local* affinities). Therefore cluster **SIZE**, between-cluster
**DISTANCE**, and the **NUMBER of blobs** are all meaningless, and the plot rearranges with **perplexity**
and the **seed**. It is a great neighbor-finder and a terrible map — and we *prove* it by measuring every
embedding against **planted truth**.

**Narrative arc (also the notebook order):**
the beautiful plot → t-SNE from scratch → **SIZE is a lie** (showpiece 1) → **DISTANCE is a lie**
(showpiece 2) → perplexity & the seed → what it **actually** preserves.

---

## What this project proves (and the one honest claim)

| Reading people give a t-SNE plot | Verdict | How we show it |
|---|---|---|
| "Big blob = big / diverse group" | **FALSE** | `size_distortion`: plotted area vs true size — they don't track |
| "Far-apart blobs = very different" | **FALSE** | `distance_distortion`: plotted gap vs true separation — they don't track |
| "N blobs = N real clusters" | **FALSE** | a **no-cluster** smooth blob is shattered into spurious clumps/gaps; apparent count shifts **6→3** with perplexity |
| "There's one t-SNE plot" | **FALSE** | `stability`: embedding rearranges across perplexity + seed |
| "Who is near whom" | **TRUE** | `neighbourhood` (trustworthiness): local neighbors survive — genuinely useful |

### Planted scenarios as actually implemented (`src/datasets/synthetic.py`, don't revert these)

These choices were calibrated so the lie is *robustly measurable*; a naive "fix" breaks the showpiece:

- **SIZE** (`make_size_scenario`): three clusters, **EQUAL point counts (150 each)**, very different
  spreads (std 8 / 0.6 / 3). t-SNE equalises density → plotted radii come out ~identical, so tiny-tight
  B is plotted as big as huge-loose A. *Unequal counts would leak size via point count — keep them equal.*
- **DISTANCE** (`make_distance_scenario`): six tight clusters at random **unequal** known separations,
  embedded with **`init="random"`** t-SNE — that is where global distance truly scrambles (r≈0.2).
  PCA-init partly preserves it (r≈0.8); show that as the honest nuance, but the showpiece uses random init.
- **NO-CLUSTER** (`make_no_cluster`): one smooth Gaussian → t-SNE invents **spurious clumps/filaments/gaps**
  (not crisp separated islands — that needs pathological perplexity ~2); k-means then "finds" fake clusters.

Keep Notebook 06 **balanced**: the lesson is "stop reading it as a map," **not** "t-SNE is useless."

---

## Stack & environment

- **Python 3.11+**, package manager **`uv`**. Everything open-source, **CPU-only, no GPU**.
- Runtime deps: `numpy`, `scipy`, `scikit-learn` (reference t-SNE, PCA, `trustworthiness`), `pandas`,
  `matplotlib`, `plotly`, `streamlit`, `pydantic`, `pydantic-settings`, `pyyaml`.
- Optional extra `umap` → `umap-learn` (open-source, keyless) for the method side-by-side.
- Dev: `pytest`, `pytest-cov`, `ruff`, `ty`, `jupyter`, `ipykernel`, `nbconvert`, `nbclient`.
- **Build/packaging:** hatchling with `[tool.hatch.build.targets.wheel] packages = ["src"]`, so `uv sync`
  installs `src` as an editable package and `from src... ` resolves from any cwd (tests, notebooks, app).
- **Keep N small — hundreds to ~2k points** — so the from-scratch t-SNE runs in seconds to a minute and
  every notebook finishes in **< 4 minutes**. Use sklearn's t-SNE only where scale is genuinely needed.
- Pairwise matrices are O(N²); small N keeps RAM modest. Don't blow this up.

---

## Repository layout

```
tsne_101/
├── config/settings.yaml          # cluster sizes, separations, perplexities, seeds (the knobs)
├── notebooks/                     # 01..06, narrative order (see below)
├── src/
│   ├── __init__.py
│   ├── config.py                  # pydantic-settings loader for config/settings.yaml
│   ├── tsne/                      # the algorithm, ALL FROM SCRATCH (numpy)
│   │   ├── affinities.py          # high-dim P: perplexity-calibrated Gaussian
│   │   ├── lowdim.py              # low-dim Q: Student-t kernel
│   │   ├── objective.py           # KL divergence + its gradient
│   │   └── optimise.py            # GD + momentum + early exaggeration   (BRITISH spelling)
│   ├── datasets/synthetic.py      # KNOWN sizes/separations + NO-CLUSTER control + known manifold
│   ├── evaluation/                # the meters (folklore → numbers)
│   │   ├── neighbourhood.py       # trustworthiness: what SURVIVES         (BRITISH spelling)
│   │   ├── size_distortion.py     # plotted area vs true size
│   │   ├── distance_distortion.py # plotted between-cluster dist vs true
│   │   ├── stability.py           # variation across perplexity + seed
│   │   └── comparison.py          # harness + optional UMAP / PCA side-by-side
│   └── visualisation.py           # shared plotting helpers                (BRITISH spelling)
├── app/streamlit_app.py
├── tests/                         # see "Testing" — assertions are the point
├── outputs/figures/ (16 PNGs)     # visuals, one set per notebook
├── outputs/data/                  # JSON: every textual/numerical result
├── pyproject.toml · uv.lock · Makefile · README.md · LICENSE (Apache-2.0)
└── .claude/skills/caveman.md      # caveman mode (gitignored, local)
```

Library import style: `from src.tsne.affinities import ...`, `from src.datasets.synthetic import ...`,
`from src.evaluation.size_distortion import ...`. Notebooks and tests import from `src` the same way.
All tunable knobs come from `config/settings.yaml` via `src/config.py` — **don't hardcode** sizes,
separations, perplexities, or seeds in modules/notebooks; read them from config.

---

## Algorithm reference (get the from-scratch math right)

Standard t-SNE (van der Maaten & Hinton, 2008). Implement exactly this; validate **qualitatively** vs sklearn.

- **High-dim conditional** (`affinities.py`): `p_{j|i} = exp(−‖xᵢ−xⱼ‖²/2σᵢ²) / Σ_{k≠i} exp(−‖xᵢ−xₖ‖²/2σᵢ²)`,
  `p_{i|i}=0`. Pick each `σᵢ` by **binary search** so `Perp(Pᵢ)=2^{H(Pᵢ)}` matches the target perplexity,
  `H(Pᵢ)=−Σⱼ p_{j|i} log₂ p_{j|i}`. Symmetrize: `p_{ij} = (p_{j|i}+p_{i|j}) / (2N)`.
- **Low-dim** (`lowdim.py`): Student-t, 1 dof. `w_{ij}=(1+‖yᵢ−yⱼ‖²)⁻¹`, `q_{ij}=w_{ij}/Σ_{k≠l} w_{kl}`, `q_{ii}=0`.
- **Objective** (`objective.py`): `C = KL(P‖Q) = Σ_{ij} p_{ij} log(p_{ij}/q_{ij})`.
  **Gradient**: `∂C/∂yᵢ = 4 Σⱼ (p_{ij}−q_{ij})(yᵢ−yⱼ)(1+‖yᵢ−yⱼ‖²)⁻¹`.
- **Optimizer** (`optimise.py`): gradient descent with **momentum** (≈0.5 for first ~250 iters, then ~0.8),
  **early exaggeration** (multiply P by ~4–12 for the first ~50–250 iters), learning rate ~100–200,
  ~1000 iters. Seed the init (small Gaussian, or PCA init) for reproducibility.

**Where global structure dies:** the objective is a sum over `p_{ij}` that are near-zero for far-apart
points, so matching far pairs contributes almost nothing — the optimizer spends all its effort on local
affinities and is free to place clusters anywhere. Point to this in Notebook 02. The distortions are **the
design, not bugs.**

---

## The meters (`src/evaluation/`)

- **`neighbourhood.py`** — trustworthiness / k-NN preservation: of each point's true near neighbors, how many
  stay near in the plot. This is the thing that **survives** → should be high. Can reuse
  `sklearn.manifold.trustworthiness`.
- **`size_distortion.py`** — measured plotted cluster area/spread vs true planted size → should **NOT** track.
- **`distance_distortion.py`** — measured plotted between-cluster distance vs true planted separation →
  should **NOT** track.
- **`stability.py`** — quantify how much the embedding changes across a perplexity sweep and across seeds
  (e.g. Procrustes-aligned displacement, neighbor-overlap, or apparent-cluster-count change). Makes
  "the picture changes" a measured curve.
- **`comparison.py`** — run the same planted data through t-SNE / UMAP / PCA and compare what each preserves
  (PCA keeps global distance but can look muddy; UMAP shares t-SNE's local focus and the **same** size/distance
  cautions — faster, slightly more global, **not a cure**).

---

## Notebooks (`notebooks/`, narrative order, each < 4 min)

1. **01_the_beautiful_plot** — the seduction: sklearn t-SNE on synthetic 6-cluster data **and real digits**
   (sklearn `digits`, 1797 pts, `TAB10` palette). Pose: what is it *safe* to conclude?
2. **02_tsne_from_scratch** — build affinities, Student-t Q, KL + gradient, optimizer; reproduce the plot +
   KL curve; show ~69% of P is ≈0 (local-only). Matches sklearn qualitatively (silhouette, trustworthiness).
3. **03_size_is_a_lie** (showpiece 1) — EQUAL-count clusters, different spreads; plotted sizes come out
   equal (CV **0.80→0.01**); tiny B plotted ~as big as huge A.
4. **04_distance_is_a_lie** (showpiece 2) — 6 clusters, unequal separations, **random-init** t-SNE;
   plotted vs true distance **r≈0.2**; near/far rank flips; **no-cluster control** → spurious clumps/gaps.
5. **05_perplexity_and_the_seed** — hierarchical data (3 groups × 2 sub-clumps); sweep perplexity
   (apparent k slides **6→3**) and seed (Procrustes disparity); "no single plot, only a family."
6. **06_what_it_actually_preserves** — swiss roll; trustworthiness (local survives, ~1.0) vs distance
   preservation (PCA wins global); valid vs invalid uses; honest-presentation rules; when to use PCA/UMAP.
   Cross-link `curse_of_dimensionality_101`, `embeddings_101`, `vector_search_101`, `dim_reduction_arena`.

---

## Streamlit app (`app/streamlit_app.py`)

1. Live embedding: pick planted clusters (sizes/separations), watch t-SNE embed, truth shown alongside.
2. Distortion meters: plotted-vs-true size and distance for the current data.
3. Perplexity & seed: slide perplexity, reroll seed, watch it rearrange live.
4. Method compare: toggle t-SNE / UMAP / PCA on the same data.

---

## Commands (Makefile)

```
make setup       # first run: install uv if needed, uv sync --all-extras, register ipykernel
make sync        # uv sync --all-extras
make lint        # format + check + typecheck  (ruff format, ruff check --fix, ty check)
make test        # pytest
make test-cov    # pytest + coverage
make notebooks   # execute every notebooks/0*.ipynb in place (nbconvert --inplace, 240s each)
make run         # streamlit app on :8501
make lab         # JupyterLab on :8888
make ci          # sync lint test
make dev         # lint test (fast loop)
```

Run everything through `uv run ...` (never a bare `python`/`pytest`). **Before declaring work done:
`make lint` and `make test` must pass clean.**

---

## Conventions & gotchas

- **British spelling in these identifiers — do NOT Americanize** (it breaks imports/paths):
  `src/tsne/optimise.py`, `src/visualisation.py`, `src/evaluation/neighbourhood.py`,
  `tests/test_neighbourhood.py`. Everything else is standard spelling.
- **Reproducibility is mandatory.** Every dataset and embedding is seeded; seeds live in
  `config/settings.yaml`. No unseeded `np.random` in library code.
- **Config, not constants.** Sizes, separations, perplexities, seeds come from `config/settings.yaml` via
  `src/config.py` (pydantic-settings + pyyaml). Keep the "planted truth" in one place so tests and notebooks
  share it.
- **ruff**: `target-version = py311`, `line-length = 99`, lint select `E,F,W,I,UP,N,B,A,SIM,PTH`, ignore
  `E501,N803,N806` (N803/N806 let math use capitals X/P/Q/Y). `pathlib` over `os.path`. Run `make lint`.
- **ty** type-checks `src/`. Keep public functions typed (numpy arrays via `numpy.typing.NDArray`).
- **pytest**: `testpaths = tests`, `addopts = -v --tb=short`.
- **Outputs:** notebooks save every figure as PNG to `outputs/figures/` and every textual/numerical result
  as JSON to `outputs/data/`. Keep the **total image count ≤ 19** (currently 16). Notebooks both save and
  display inline via `save_fig(fig, path, close=False)`; use `constrained_layout=True` for multi-panel grids.
- Validate from-scratch t-SNE **qualitatively** vs sklearn (same neighborhoods / clusters), not numerically
  identical — different optimizers won't match element-wise.

---

## Testing (`tests/`) — the assertions ARE the thesis

Several tests assert the **counter-intuitive** result; don't "fix" them to assert the intuitive one.

| Test | Asserts |
|---|---|
| `test_affinities.py` | from-scratch P matches a reference for a known perplexity |
| `test_from_scratch.py` | from-scratch t-SNE matches sklearn **qualitatively** on the same data |
| `test_size_distortion.py` | plotted size **does NOT** track true size |
| `test_distance_distortion.py` | plotted distance **does NOT** track true distance (random-init, r<0.6); PCA keeps it better |
| `test_neighbourhood.py` | local neighborhoods **ARE** preserved (trustworthiness high) |

Keep N tiny and seeds fixed so these run fast and deterministically in CI.

---

## Success criteria / definition of done

- From-scratch affinities match reference P (asserted); from-scratch t-SNE matches sklearn qualitatively (asserted).
- Size distortion, distance distortion asserted (do **not** track); neighborhood preservation asserted (high).
- Blobs-from-noise demonstrated; instability across perplexity+seed demonstrated; method compare demonstrated.
- Honest-presentation rules documented in NB06: **report perplexity + seed, show more than one embedding,
  never quantify off the plot; reach for PCA/UMAP when you need global structure or distances.**
- All open-source, CPU, no GPU. Every notebook < 4 min on a 2-CPU Codespace. `make lint` and `make test` green.

---

## Guardrails / don'ts

- Don't add a GPU dep, a keyed/online service, or anything that needs more than 2 CPU / 8 GB.
- Don't scale N into the many-thousands for the from-scratch path (it's O(N²) and slow).
- Don't present the debunk as "t-SNE is useless" — NB06 stays measured and names the real, valid uses.
- Don't hardcode planted truth; don't leave randomness unseeded; don't Americanize the British module names.

---

## Token rules

- **Caveman mode: ON** (see `.claude/skills/caveman.md`). Code-first, terse answers, minimal prose.
- `/compact` at notebook boundaries to keep context lean.

---

## References

- van der Maaten & Hinton (2008), *Visualizing Data using t-SNE*, JMLR.
- Hinton & Roweis (2003), *Stochastic Neighbor Embedding*, NeurIPS.
- Wattenberg, Viégas & Johnson (2016), *How to Use t-SNE Effectively*, Distill.
- McInnes, Healy & Melville (2018), *UMAP*, arXiv:1802.03426.
- Kobak & Berens (2019), *The Art of Using t-SNE for Single-Cell Transcriptomics*, Nat. Commun.
- Chari & Pachter (2023), *The Specious Art of Single-Cell Genomics*, PLOS Comput. Biol.
