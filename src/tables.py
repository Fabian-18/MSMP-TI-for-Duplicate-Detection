"""Tables of the LSH + MSM results, saved as Markdown and LaTeX in ``results/tables/``.

    msm_full_<representation> : every (b, r) of one representation, plus MSM on all pairs
    msm_summary               : per representation the (b, r) closest to 1%, 5% and 10% of
                                comparisons and the best F1, plus MSM on all pairs
    msm_parameters            : mean tuned MSM parameters for the rows of msm_summary

The LaTeX tables use booktabs.

Usage (from the project root, after ``python run_experiments.py msm``): python src/tables.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

from lsh import threshold

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"

LABELS = {"msmp-ti": "MSMP-TI", "msmp": "MSMP", "none": "MSM, all pairs"}
TARGET_FRACTIONS = (0.01, 0.05, 0.10)
PARAMETERS = ("alpha", "beta", "gamma", "mu", "epsilon")


def read_mean_rows(path=RESULTS_DIR / "msm_bootstraps_mean.csv"):
    """Mean MSM results; numbers as floats, representation, b and r as strings."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            if key not in ("representation", "b", "r"):
                row[key] = float(value)
    return rows


def mean_parameters(path=RESULTS_DIR / "msm_bootstraps.csv"):
    """Dict (representation, b, r) -> mean tuned parameters and mean train F1."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for row in rows:
        groups.setdefault((row["representation"], row["b"], row["r"]), []).append(row)
    return {setting: {key: float(np.mean([float(row[key]) for row in members]))
                      for key in PARAMETERS + ("train_F1",)}
            for setting, members in groups.items()}


def summary_rows(rows):
    """(label, row) pairs of the summary table; a row picked twice is listed once.

    Targets above the largest fraction a representation reaches are skipped.
    """
    result = []
    for representation in ("msmp-ti", "msmp"):
        own = [row for row in rows if row["representation"] == representation]
        if not own:
            continue
        max_fraction = max(row["fraction"] for row in own)
        picks = {}   # (b, r) -> (labels, row)
        for target in TARGET_FRACTIONS:
            if target > max_fraction:
                continue
            row = min(own, key=lambda row: abs(row["fraction"] - target))
            picks.setdefault((row["b"], row["r"]), ([], row))[0].append(f"≈{target:.0%}")
        best = max(own, key=lambda row: row["F1"])
        picks.setdefault((best["b"], best["r"]), ([], best))[0].append("best F1")
        for labels, row in picks.values():
            result.append((", ".join(labels), row))
    result.extend(("all pairs", row) for row in rows if row["representation"] == "none")
    return result


def markdown(header, body, align):
    """Markdown table; ``align`` has one 'l' or 'r' per column."""
    rule = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return "\n".join(lines) + "\n"


def latex(header, body, align, caption, label, groups=()):
    """booktabs LaTeX table; a \\midrule goes before every row index in ``groups``."""
    def escape(text):
        return (text.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")
                .replace("≈", r"$\approx$").replace("±", r"$\pm$"))

    lines = [r"\begin{table}", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{" + "".join(align) + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for i, cells in enumerate(body):
        if i in groups:
            lines.append(r"\midrule")
        lines.append(" & ".join(escape(c) for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write(name, header, body, align, caption, groups=(), tex_header=None):
    """Save one table as ``<name>.md`` and ``<name>.tex`` and print the Markdown."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md = markdown(header, body, align)
    (TABLES_DIR / f"{name}.md").write_text(f"{caption}\n\n{md}", encoding="utf-8")
    tex_header = tex_header or [h.replace("%", r"\%") for h in header]
    (TABLES_DIR / f"{name}.tex").write_text(
        latex(tex_header, body, align, caption, f"tab:{name}", groups), encoding="utf-8")
    print(f"\n{caption}\n\n{md}Saved {TABLES_DIR / name}.md/.tex")


def fraction_text(x):
    """Fraction with 4 decimals; tiny fractions in scientific notation."""
    return f"{x:.4f}" if x >= 1e-4 or x == 0 else f"{x:.1e}"


def setting_name(row):
    """'(b, r)', or '–' for MSM on all pairs."""
    return "–" if row["b"] == "all" else f"({row['b']}, {row['r']})"


def group_breaks(picked):
    """Row indices where the representation changes."""
    return [i for i in range(1, len(picked))
            if picked[i][1]["representation"] != picked[i - 1][1]["representation"]]


def full_tables(rows):
    """One table per representation with every (b, r), plus MSM on all pairs."""
    all_pairs = [row for row in rows if row["representation"] == "none"]
    header = ["b", "r", "t", "Fraction", "PC", "PQ", "Precision", "Recall",
              "F1", "F1 sd", "MSM pairs", "MSM time (s)"]
    for representation in ("msmp-ti", "msmp"):
        own = sorted((row for row in rows if row["representation"] == representation),
                     key=lambda row: row["fraction"])
        if not own:
            continue
        body = []
        for row in own + all_pairs:
            t = "–" if row["b"] == "all" else f"{threshold(int(row['b']), int(row['r'])):.3f}"
            body.append([row["b"], row["r"], t, fraction_text(row["fraction"]),
                         f"{row['PC']:.3f}", f"{row['PQ']:.4f}",
                         f"{row['precision']:.3f}", f"{row['recall']:.3f}",
                         f"{row['F1']:.3f}", f"{row['F1_sd']:.3f}",
                         f"{row['msm_pairs']:.0f}", f"{row['msm_time']:.2f}"])
        n = int(own[0]["n_bootstraps"])
        caption = (f"LSH + MSM with {LABELS[representation]} for every LSH setting (b, r), "
                   f"mean over {n} bootstraps. The last row is MSM on all pairs.")
        write(f"msm_full_{representation}", header, body, ["r"] * len(header), caption,
              groups=(len(own),))


def summary_table(rows):
    """The compact table; returns its (label, row) pairs."""
    picked = summary_rows(rows)
    header = ["Method", "Setting", "(b, r)", "Fraction", "PC", "Precision", "Recall", "F1"]
    body = [[LABELS[row["representation"]], label, setting_name(row),
             fraction_text(row["fraction"]), f"{row['PC']:.3f}", f"{row['precision']:.3f}",
             f"{row['recall']:.3f}", f"{row['F1']:.3f} ± {row['F1_sd']:.3f}"]
            for label, row in picked]
    n = int(picked[0][1]["n_bootstraps"])
    caption = (f"LSH + MSM at the (b, r) closest to 1%, 5% and 10% of comparisons (when "
               f"reachable) and at the best F1. Mean over {n} bootstraps; F1 is mean ± "
               f"standard deviation.")
    write("msm_summary", header, body, ["l", "l", "r", "r", "r", "r", "r", "r"], caption,
          groups=group_breaks(picked))
    return picked


def parameter_table(picked, params):
    """Mean tuned MSM parameters for the rows of the summary table."""
    header = ["Method", "Setting", "(b, r)", "α", "β", "γ", "μ", "ε", "Train F1"]
    tex_header = ["Method", "Setting", "(b, r)", r"$\alpha$", r"$\beta$",
                  r"$\gamma$", r"$\mu$", r"$\epsilon$", "Train F1"]
    body = []
    for label, row in picked:
        p = params[(row["representation"], row["b"], row["r"])]
        body.append([LABELS[row["representation"]], label, setting_name(row),
                     *(f"{p[key]:.2f}" for key in PARAMETERS), f"{p['train_F1']:.3f}"])
    caption = ("MSM parameters chosen on the train sets (mean over the bootstraps) "
               "for the settings of the summary table.")
    write("msm_parameters", header, body, ["l", "l", "r"] + ["r"] * 6, caption,
          groups=group_breaks(picked), tex_header=tex_header)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # the Windows console cannot print ≈ and ±
    mean_rows = read_mean_rows()
    full_tables(mean_rows)
    picked_rows = summary_table(mean_rows)
    parameter_table(picked_rows, mean_parameters())
