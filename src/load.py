"""Load the TV data set and build the true duplicate pairs.

The modelID is kept apart for the true duplicates and is never shown to the
method; the url is dropped.
"""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"


def load_products(path=DATA_PATH):
    """Return (products, model_ids).

    ``products[i]`` is a dict with ``id``, ``shop``, ``title`` and ``features``;
    ``model_ids[i]`` is its gold label.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    products, model_ids = [], []
    for model_id in sorted(raw):  # sorted, so the ids are the same on every run
        for offer in raw[model_id]:
            products.append({
                "id": len(products),
                "shop": offer["shop"],
                "title": offer["title"],
                "features": dict(offer.get("featuresMap", {})),
            })
            model_ids.append(model_id)
    return products, model_ids


def true_duplicates(model_ids, subset=None):
    """Set of true duplicate pairs (i, j), i < j, optionally within ``subset``."""
    ids = range(len(model_ids)) if subset is None else sorted(set(subset))
    groups = defaultdict(list)
    for i in ids:
        groups[model_ids[i]].append(i)
    return {pair for group in groups.values() for pair in combinations(group, 2)}
