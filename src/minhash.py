"""Hand-written minhash signatures.

Terms get integer ids x, and hash function i is h_i(x) = (a_i + b_i * x) mod p
with p = 2^31 - 1 (prime) and random a_i, b_i >= 1. A signature entry is the
minimum hash over the terms of a product; two signatures agree on a row with
probability equal to the Jaccard similarity of the two sets.
"""

import numpy as np

PRIME = 2**31 - 1   # Mersenne prime; b * x < 2^62 fits in int64
EMPTY = PRIME       # signature value of an empty set


def sets_to_ids(term_sets):
    """Map term strings to integer ids; returns (id arrays per product, vocabulary)."""
    vocabulary = sorted(set().union(*term_sets))
    index = {term: x for x, term in enumerate(vocabulary)}
    id_sets = [np.array(sorted(index[t] for t in terms), dtype=np.int64)
               for terms in term_sets]
    return id_sets, vocabulary


def make_hash_functions(n_hashes, seed=0, prime=PRIME):
    """Random coefficients (a, b) of ``n_hashes`` hash functions."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, prime, size=n_hashes, dtype=np.int64)
    b = rng.integers(1, prime, size=n_hashes, dtype=np.int64)  # b != 0
    return a, b


def minhash_signatures(id_sets, vocab_size, n_hashes, seed=0, prime=PRIME):
    """Signature matrix (n_hashes x n_products); empty sets get ``EMPTY``."""
    a, b = make_hash_functions(n_hashes, seed=seed, prime=prime)
    x = np.arange(vocab_size, dtype=np.int64)
    H = (a[:, None] + b[:, None] * x[None, :]) % prime   # H[i, x] = h_i(x)

    signatures = np.full((n_hashes, len(id_sets)), EMPTY, dtype=np.int64)
    for j, ids in enumerate(id_sets):
        if len(ids) > 0:
            signatures[:, j] = H[:, ids].min(axis=1)
    return signatures


def signatures_from_sets(term_sets, n_hashes, seed=0):
    """Signature matrix of a list of term sets."""
    id_sets, vocabulary = sets_to_ids(term_sets)
    return minhash_signatures(id_sets, len(vocabulary), n_hashes, seed=seed)
