"""Shared plotting helpers with one readable, colourblind-safe style.

Colours are the Okabe-Ito categorical palette (assigned in fixed order, never cycled),
which is designed to stay distinct under the common forms of colour-vision deficiency.
Every figure uses large fonts and is saved at 150 dpi with tight bounding boxes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

# Okabe-Ito, ordered for maximum separation on a white surface (yellow/black dropped to
# the end because they read poorly as point fills).
PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
)

# Standard 10-colour qualitative set, for the rare case of >8 categories (e.g. the ten
# digit classes). Okabe-Ito (PALETTE) stays the default everywhere else.
TAB10: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)

TRUTH_COLOR = "#2B2B2B"
ACCENT = "#0072B2"
WARN = "#D55E00"


def apply_theme() -> None:
    """Install the house matplotlib style. Call once at the top of each notebook."""
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def color_for(index: int) -> str:
    """Stable colour for a cluster index."""
    return PALETTE[index % len(PALETTE)]


def scatter_embedding(
    ax: Axes,
    Y: NDArray[np.float64],
    labels: NDArray[np.int_],
    names: list[str] | None = None,
    title: str | None = None,
    show_legend: bool = True,
    point_size: float = 18.0,
    palette: tuple[str, ...] | None = None,
) -> Axes:
    """Scatter a 2-D embedding coloured by cluster label, with a readable legend."""
    colors = palette if palette is not None else PALETTE
    unique = np.unique(labels)
    for k in unique:
        mask = labels == k
        label = names[int(k)] if names is not None and int(k) < len(names) else f"cluster {k}"
        ax.scatter(
            Y[mask, 0],
            Y[mask, 1],
            s=point_size,
            c=colors[int(k) % len(colors)],
            alpha=0.85,
            linewidths=0.3,
            edgecolors="white",
            label=label,
        )
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.set_aspect("equal", adjustable="datalim")
    if title:
        ax.set_title(title)
    if show_legend and len(unique) > 1:
        ax.legend(loc="best", markerscale=1.8, scatterpoints=1)
    return ax


def grouped_bars(
    ax: Axes,
    categories: list[str],
    series: dict[str, NDArray[np.float64]],
    ylabel: str = "",
    title: str | None = None,
) -> Axes:
    """Grouped bar chart for comparing, e.g., true vs plotted cluster size."""
    n_groups = len(categories)
    n_series = len(series)
    width = 0.8 / max(n_series, 1)
    base = np.arange(n_groups)
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (n_series - 1) / 2) * width
        ax.bar(base + offset, values, width=width * 0.92, color=color_for(i), label=name)
    ax.set_xticks(base)
    ax.set_xticklabels(categories, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if title:
        ax.set_title(title)
    ax.legend(loc="best")
    return ax


def truth_vs_plot_scatter(
    ax: Axes,
    true_values: NDArray[np.float64],
    plotted_values: NDArray[np.float64],
    xlabel: str,
    ylabel: str,
    title: str | None = None,
) -> Axes:
    """Scatter true vs plotted quantities; a faithful method would hug the dashed line."""
    ax.scatter(true_values, plotted_values, s=55, c=ACCENT, edgecolors="white", linewidths=0.6)
    both = np.concatenate([np.ravel(true_values), np.ravel(plotted_values)])
    lo = float(np.min(both))
    hi = float(np.max(both))
    pad = 0.05 * (hi - lo + 1e-9)
    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        ls="--",
        color=TRUTH_COLOR,
        lw=1.5,
        label="faithful (y = x)",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(loc="best")
    return ax


def save_fig(fig: Figure, path: str | Path, close: bool = True) -> Path:
    """Save a figure as PNG, creating parent folders. Pass ``close=False`` in a notebook
    to also keep it for inline display."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if close:
        plt.close(fig)
    return out
