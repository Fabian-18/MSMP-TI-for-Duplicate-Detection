"""Bootstrap splits and evaluation measures.

Pairs are unordered product pairs (i, j) with i < j.

    PQ  = duplicates found / comparisons (candidate pairs)
    PC  = duplicates found / all true duplicates
    F1* = harmonic mean of PQ and PC
    fraction of comparisons = candidate pairs / all possible pairs
    precision, recall, F1   = of the final duplicate predictions (after MSM)
"""

import numpy as np


def bootstrap_split(n_products, seed):
    """(train, test): unique drawn products and out-of-bag products, as sorted id arrays."""
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_products, size=n_products)
    train = np.unique(drawn)
    test = np.setdiff1d(np.arange(n_products), train)
    return train, test


def to_global_pairs(local_pairs, ids):
    """Map pairs of positions in the sorted array ``ids`` to product id pairs."""
    return {(int(ids[i]), int(ids[j])) for i, j in local_pairs}


def average_metrics(rows, group_by, measures):
    """Mean and standard deviation (``<measure>_sd``) of ``measures`` per ``group_by`` setting."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_by), []).append(row)
    result = []
    for setting, members in groups.items():
        out = dict(zip(group_by, setting))
        for m in measures:
            values = np.array([row[m] for row in members], dtype=float)
            out[m] = float(values.mean())
            out[f"{m}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        out["n_bootstraps"] = len(members)
        result.append(out)
    return result


def total_pairs(n_products):
    """Number of possible pairs N(N-1)/2."""
    return n_products * (n_products - 1) // 2


def lsh_metrics(candidates, true_pairs, n_products):
    """Candidates, duplicates found, fraction of comparisons, PQ, PC and F1* as a dict."""
    found = len(candidates & true_pairs)
    pq = found / len(candidates) if candidates else 0.0
    pc = found / len(true_pairs) if true_pairs else 0.0
    return {
        "candidates": len(candidates),
        "found": found,
        "fraction": len(candidates) / total_pairs(n_products),
        "PQ": pq,
        "PC": pc,
        "F1*": 2 * pq * pc / (pq + pc) if pq + pc else 0.0,
    }


def pc_at_fraction(rows, target):
    """PC at fraction ``target``, linearly interpolated between the (b, r) points.

    ``rows`` are the LSH results of one run. The point (0, 0) is added; for
    equal fractions the highest PC is used.
    """
    best = {0.0: 0.0}
    for row in rows:
        f = row["fraction"]
        best[f] = max(best.get(f, 0.0), row["PC"])
    fractions = np.array(sorted(best))
    pcs = np.array([best[f] for f in fractions])
    return float(np.interp(target, fractions, pcs))


def classification_metrics(predicted, true_pairs):
    """Predicted pairs, true positives, precision, recall and F1 as a dict."""
    tp = len(predicted & true_pairs)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(true_pairs) if true_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"predicted": len(predicted), "TP": tp,
            "precision": precision, "recall": recall, "F1": f1}
