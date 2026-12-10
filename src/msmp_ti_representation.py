"""MSMP-TI product representation: top-k title terms + top-l attribute terms.

Each product becomes one set of terms: its k highest TF-IDF terms of the
title, joined with its l highest TF-IDF terms of the attribute values that
contain a digit. Titles and attributes have separate TF-IDF models and quotas.
Terms are not prefixed by source, so "47inch" in a title matches "47inch" in
an attribute.
"""

import re

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN_PATTERN = r"[^\s]+"   # cleaned text is space-separated; keep "69.5inch" whole
MIN_DF = 2                  # a term must occur in at least 2 products
TITLE_MIN_SHOPS = 1         # title terms: no cross-shop filter
ATTR_MIN_SHOPS = 2          # attribute terms: must occur in at least 2 shops

_HAS_DIGIT = re.compile(r"\d")


def build_vocabulary(docs, shops, min_df, min_shops):
    """Sorted terms in at least ``min_df`` products and ``min_shops`` shops."""
    df, term_shops = {}, {}
    for doc, shop in zip(docs, shops):
        for term in set(doc.split()):
            df[term] = df.get(term, 0) + 1
            term_shops.setdefault(term, set()).add(shop)
    return sorted(t for t in df if df[t] >= min_df and len(term_shops[t]) >= min_shops)


def top_terms(docs, shops, n, min_shops, binary_tf):
    """The ``n`` highest TF-IDF terms of every document, as a list of sets.

    ``binary_tf`` sets tf to 1, so the ranking depends on idf only.
    """
    if n == 0:
        return [set() for _ in docs]
    vocabulary = build_vocabulary(docs, shops, MIN_DF, min_shops)
    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False,
                                 vocabulary=vocabulary, binary=binary_tf)
    weights = csr_matrix(vectorizer.fit_transform(docs))
    terms = vectorizer.get_feature_names_out()

    result = []
    for i in range(weights.shape[0]):
        start, end = weights.indptr[i], weights.indptr[i + 1]
        cols, vals = weights.indices[start:end], weights.data[start:end]
        result.append({terms[j] for j in cols[np.argsort(-vals)[:n]]})
    return result


def attribute_doc(product):
    """The words of the attribute values that contain a digit, as one string."""
    words = []
    for value in product["features"].values():
        words.extend(w for w in value.split() if _HAS_DIGIT.search(w))
    return " ".join(words)


def represent(products, k, l):
    """MSMP-TI set of every (cleaned) product: top-k title | top-l attribute terms.

    The TF-IDF models are fitted on ``products`` only (no labels are used).
    """
    shops = [p["shop"] for p in products]
    titles = top_terms([p["title"] for p in products], shops, k,
                       min_shops=TITLE_MIN_SHOPS, binary_tf=False)
    attributes = top_terms([attribute_doc(p) for p in products], shops, l,
                           min_shops=ATTR_MIN_SHOPS, binary_tf=True)
    return [t | a for t, a in zip(titles, attributes)]
