"""Hand-written LSH banding on minhash signatures.

The n_hashes = b * r signature rows are split into b bands of r rows. Products
with the same r values in a band share a bucket; two products that share a
bucket in at least one band are a candidate pair. A pair with Jaccard
similarity s becomes a candidate with probability 1 - (1 - s^r)^b, which
rises steeply around the threshold t = (1/b)^(1/r).
"""

from collections import defaultdict
from itertools import combinations

import numpy as np

from minhash import EMPTY


def valid_band_settings(n_hashes):
    """All (b, r) with b * r == n_hashes, from many bands to few."""
    return [(n_hashes // r, r) for r in range(1, n_hashes + 1) if n_hashes % r == 0]


def threshold(b, r):
    """Approximate similarity threshold t = (1/b)^(1/r)."""
    return (1 / b) ** (1 / r)


def band_buckets(signatures, b, r):
    """Yield per band a dict: band vector -> product columns; empty sets are skipped."""
    n_hashes, n_products = signatures.shape
    if b * r > n_hashes:
        raise ValueError(f"b * r = {b * r} is larger than the {n_hashes} signature rows")

    non_empty = [j for j in range(n_products) if not np.all(signatures[:, j] == EMPTY)]
    for band in range(b):
        rows = signatures[band * r:(band + 1) * r]
        buckets = defaultdict(list)
        for j in non_empty:
            buckets[rows[:, j].tobytes()].append(j)   # the r values are the bucket key
        yield buckets


def candidate_pairs(signatures, b, r):
    """Set of candidate pairs (i, j), i < j, as column indices of ``signatures``."""
    candidates = set()
    for buckets in band_buckets(signatures, b, r):
        for members in buckets.values():
            if len(members) > 1:
                candidates.update(combinations(members, 2))
    return candidates
