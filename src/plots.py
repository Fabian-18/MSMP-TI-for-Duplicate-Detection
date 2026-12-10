"""Figures of the results, saved as PDF and PNG in ``results/figures/``.

    pair_completeness, pair_quality, f1_star : LSH measures against the fraction of comparisons
    f1_msm                                   : F1 after MSM, with MSM on all pairs as a dashed line
    kl_grid                                  : MSMP-TI PC at 5% for every (k, l)

Each curve point is one (b, r) setting, averaged over the bootstraps.

Usage (from the project root, after the experiments): python src/plots.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write files only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# representation -> (label, color, marker); colorblind-safe pair, different markers for print
SERIES = {
    "msmp-ti": ("MSMP-TI", "#257de0", "o"),
    "msmp": ("MSMP", "#f47230", "s"),
}
SEQUENTIAL = LinearSegmentedColormap.from_list(   # heatmap: light = low, dark = high
    "blue_ramp", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
EMPTY_CELL_COLOR = "#f2f2f2"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"


def read_rows(path):
    """Rows of a results CSV as dicts."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def group_curves(rows, measures):
    """Dict representation -> points (b, r, fraction, measures) sorted by fraction."""
    curves = {}
    for representation in SERIES:
        points = [{"b": int(row["b"]), "r": int(row["r"]),
                   "fraction": float(row["fraction"]),
                   **{m: float(row[m]) for m in measures}}
                  for row in rows if row["representation"] == representation]
        if points:
            curves[representation] = sorted(points, key=lambda p: p["fraction"])
    return curves


def style_axes(ax, xlabel, ylabel):
    """Light grid behind the data, no top and right spines."""
    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, color=TEXT_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelcolor=TEXT_COLOR)


def save_figure(fig, name):
    """Save ``fig`` as ``results/figures/<name>.pdf`` and ``.png``."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"Saved {FIGURES_DIR / name}.pdf/.png")


def plot_measure(curves, measure, ylabel, out_name, ylim=None, reference=None,
                 legend_loc="best", max_fraction=None):
    """One measure against the fraction of comparisons; ``reference`` = (value, label) line.

    ``max_fraction`` cuts the x-axis off at that fraction.
    """
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    if reference is not None:
        value, label = reference
        ax.axhline(value, color=MUTED_COLOR, linewidth=1, linestyle="--", zorder=1)
        ax.annotate(label, xy=(1, value), xycoords=("axes fraction", "data"),
                    xytext=(0, -4), textcoords="offset points",
                    ha="right", va="top", fontsize=8, color=MUTED_COLOR)
    for representation, points in curves.items():
        label, color, marker = SERIES[representation]
        ax.plot([p["fraction"] for p in points], [p[measure] for p in points],
                label=label, color=color, linewidth=2, marker=marker, markersize=4,
                markeredgecolor="white", markeredgewidth=0.8, zorder=2)
    style_axes(ax, "Fraction of comparisons", ylabel)
    if len(curves) > 1:
        legend = ax.legend(loc=legend_loc, fontsize=8, frameon=False)
        for text in legend.get_texts():
            text.set_color(TEXT_COLOR)
    ax.set_xlim(0, max_fraction)
    if max_fraction is not None:
        ax.set_xticks(np.linspace(0, max_fraction, 5))   # 5 readable ticks
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    save_figure(fig, out_name)


def plot_lsh(path=RESULTS_DIR / "lsh_bootstraps_mean.csv"):
    """PC, PQ and F1* figures."""
    curves = group_curves(read_rows(path), ["PC", "PQ", "F1*"])
    plot_measure(curves, "PC", "Pair completeness", "pair_completeness",
                 ylim=(0, 1.02), legend_loc="lower right")
    plot_measure(curves, "PQ", "Pair quality", "pair_quality", legend_loc="upper right",
                 max_fraction=0.2)
    plot_measure(curves, "F1*", "F1*", "f1_star", legend_loc="upper right",
                 max_fraction=0.2)


def plot_msm(path=RESULTS_DIR / "msm_bootstraps_mean.csv", show_all_pairs=True):
    """F1 figure; with ``show_all_pairs`` MSM on all pairs is a dashed line."""
    rows = read_rows(path)
    curves = group_curves([row for row in rows if row["b"] != "all"], ["F1"])
    all_pairs = next((float(row["F1"]) for row in rows if row["b"] == "all"), None)
    reference = None
    if show_all_pairs and all_pairs is not None:
        reference = (all_pairs, f"MSM on all pairs (F1 = {all_pairs:.3f})")
    plot_measure(curves, "F1", "F1", "f1_msm", reference=reference)


def plot_kl_grid(path=RESULTS_DIR / "kl_grid_mean.csv"):
    """Heatmap of the MSMP-TI PC at the target fraction per (k, l); best cell in bold."""
    rows = read_rows(path)
    target = float(rows[0]["target_fraction"])
    scores = {(int(row["k"]), int(row["l"])): float(row["PC_at_target"])
              for row in rows if row["representation"] == "msmp-ti"}
    msmp = next((float(row["PC_at_target"]) for row in rows
                 if row["representation"] == "msmp"), None)
    ks = sorted({k for k, _ in scores})
    ls = sorted({l for _, l in scores})
    grid = np.array([[scores.get((k, l), np.nan) for l in ls] for k in ks])
    vmin, vmax = np.nanmin(grid), np.nanmax(grid)

    cmap = SEQUENTIAL.copy()
    cmap.set_bad(EMPTY_CELL_COLOR)
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    image = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=vmin, vmax=vmax,
                      origin="upper", aspect="auto")
    ax.set_xticks(np.arange(len(ls) + 1) - 0.5, minor=True)   # white gaps between cells
    ax.set_yticks(np.arange(len(ks) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    for i in range(len(ks)):
        for j in range(len(ls)):
            value = grid[i, j]
            if np.isnan(value):
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color=MUTED_COLOR)
                continue
            dark_cell = (value - vmin) / max(vmax - vmin, 1e-12) > 0.55
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if dark_cell else TEXT_COLOR,
                    fontweight="bold" if value == vmax else "normal")

    ax.set_xticks(range(len(ls)), [str(l) for l in ls])
    ax.set_yticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel("l (attribute terms)", color=TEXT_COLOR)
    ax.set_ylabel("k (title terms)", color=TEXT_COLOR)
    ax.tick_params(which="major", length=0, labelcolor=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    title = f"MSMP-TI pair completeness at {target:.0%} of comparisons"
    if msmp is not None:
        title += f"\nMSMP at the same fraction: {msmp:.2f}"
    ax.set_title(title, fontsize=9, color=TEXT_COLOR)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=8, colors=MUTED_COLOR, labelcolor=TEXT_COLOR)
    fig.tight_layout()
    save_figure(fig, "kl_grid")


if __name__ == "__main__":
    plot_lsh()
    if (RESULTS_DIR / "msm_bootstraps_mean.csv").exists():
        plot_msm()
    if (RESULTS_DIR / "kl_grid_mean.csv").exists():
        plot_kl_grid()
