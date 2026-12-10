"""Multi-component Similarity Method (MSM).

Pairs from the same shop or with different known brands are never compared.
For the other pairs, hSim combines three parts: the similarity of matching
keys (q-gram similarity), the model-word overlap of the non-matching keys,
and the title similarity of TMWM. Products are then grouped by adapted
single-linkage clustering, where a cluster distance is infinite as soon as
one pair inside it is infinite.

The parameter-free parts of every pair are computed once (``PairScores``),
so the grid search over (alpha, beta, gamma, mu, epsilon) is fast.
"""

import heapq
import re
from collections import Counter, defaultdict
from functools import lru_cache
from math import sqrt

import numpy as np

Q = 3
PAD = "#"   # padding character for q-grams; does not occur in cleaned text


# ---------------------------------------------------------------------------
# q-gram similarity
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def qgrams(s, q=Q):
    """Multiset of the q-grams of ``s``, padded with q - 1 characters on both sides."""
    padded = PAD * (q - 1) + s + PAD * (q - 1)
    return Counter(padded[i:i + q] for i in range(len(padded) - q + 1))


def qgram_distance(g1, g2):
    """Number of q-gram occurrences that differ between two multisets."""
    return sum(abs(g1[g] - g2[g]) for g in g1.keys() | g2.keys())


@lru_cache(maxsize=None)
def _calc_sim_cached(s1, s2, q):
    g1, g2 = qgrams(s1, q), qgrams(s2, q)
    n1, n2 = sum(g1.values()), sum(g2.values())
    return (n1 + n2 - qgram_distance(g1, g2)) / (n1 + n2)


def calc_sim(s1, s2, q=Q):
    """q-gram similarity (n1 + n2 - qGramDistance) / (n1 + n2); symmetric and cached."""
    if s1 > s2:
        s1, s2 = s2, s1
    return _calc_sim_cached(s1, s2, q)


# ---------------------------------------------------------------------------
# Brands, shops and eligible pairs
# ---------------------------------------------------------------------------

# TV brands, with alternative spellings
BRANDS = {
    "affinity": [], "avue": [], "azend": [], "coby": [], "compaq": [],
    "contex": [], "craig": [], "curtisyoung": [], "dynex": [], "elo": [],
    "epson": [], "gpx": [], "haier": [], "hannspree": [], "hello kitty": [],
    "hisense": [], "hiteker": [], "hp": [], "insignia": [], "jvc": [],
    "lg": [], "magnavox": [], "mitsubishi": [], "naxa": [], "nec": [],
    "optoma": [], "panasonic": ["pansonic"], "philips": [], "proscan": [],
    "pyle": [], "rca": [], "samsung": [], "sansui": [], "sanyo": [],
    "sceptre": [], "seiki": [], "sharp": [], "sigmac": [], "sony": [],
    "sunbritetv": ["sunbrite"], "supersonic": [], "tcl": [], "toshiba": [],
    "upstar": [], "venturer": [], "viewsonic": [], "viore": [], "vizio": [],
    "westinghouse": [],
}
BRAND_KEYS = ("brand", "brand name", "manufacturer")   # feature keys that name the brand

_SPELLING_TO_BRAND = {s: b for b, aliases in BRANDS.items() for s in [b, *aliases]}
_BRAND_RE = re.compile(   # longest spelling first
    r"\b(" + "|".join(sorted(map(re.escape, _SPELLING_TO_BRAND), key=len, reverse=True)) + r")\b"
)


def find_brand(text):
    """First brand mentioned in ``text``, or None."""
    match = _BRAND_RE.search(text)
    return _SPELLING_TO_BRAND[match.group(1)] if match else None


def detect_brand(product):
    """Brand from the title, else from a brand feature, else None."""
    brand = find_brand(product["title"])
    if brand is None:
        for key in BRAND_KEYS:
            if key in product["features"]:
                brand = find_brand(product["features"][key])
                if brand is not None:
                    break
    return brand


def add_brands(products):
    """Copies of the products with a ``brand`` field."""
    return [{**p, "brand": detect_brand(p)} for p in products]


def same_shop(p1, p2):
    """True if both products come from the same shop."""
    return p1["shop"] == p2["shop"]


def diff_brand(p1, p2):
    """True if both brands are known and different."""
    return p1["brand"] is not None and p2["brand"] is not None and p1["brand"] != p2["brand"]


def eligible_pairs(products, candidates):
    """The candidate pairs MSM scores: other shop and not a different brand."""
    return [(i, j) for i, j in candidates
            if not same_shop(products[i], products[j])
            and not diff_brand(products[i], products[j])]


# ---------------------------------------------------------------------------
# Model words
# ---------------------------------------------------------------------------

# A model word contains both a numeric and a non-numeric part.
MODEL_WORD_RE = re.compile(r"[a-zA-Z0-9]*(?:(?:[0-9]+[^0-9, ]+)|(?:[^0-9, ]+[0-9]+))[a-zA-Z0-9]*")


def model_words(text):
    """Set of model words in ``text``."""
    return {m.group(0) for m in MODEL_WORD_RE.finditer(text)}


def ex_mw(features):
    """exMW: all model words in the values of a dict of key-value pairs."""
    words = set()
    for value in features.values():
        words |= model_words(value)
    return words


def mw(c, d):
    """Share of matching model words of two sets (Jaccard similarity)."""
    union = c | d
    return len(c & d) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# Title similarity (TMWM)
# ---------------------------------------------------------------------------

APPROX_SAME = 0.5        # non-numeric parts "approximately the same": normalised Levenshtein < 0.5
COSINE_WEIGHT = 0.5      # initial sim = w * cosine + (1 - w) * avgLvSim(title words)
MODEL_WORD_WEIGHT = 0.5  # updated sim = d * avgLvSim(model words) + (1 - d) * initial sim

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


@lru_cache(maxsize=None)
def levenshtein(a, b):
    """Levenshtein edit distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1,                  # delete ca
                               current[j - 1] + 1,               # insert cb
                               previous[j - 1] + (ca != cb)))    # substitute
        previous = current
    return previous[-1]


def norm_lv(a, b):
    """Levenshtein distance divided by the length of the longer string."""
    longest = max(len(a), len(b))
    return levenshtein(a, b) / longest if longest else 0.0


def avg_lv_sim(pairs):
    """Average Levenshtein similarity of word pairs, weighted by word length."""
    num = den = 0.0
    for x, y in pairs:
        weight = len(x) + len(y)
        num += (1 - norm_lv(x, y)) * weight
        den += weight
    return num / den if den else 0.0


def cosine_sim(words_a, words_b):
    """Cosine similarity of two word sets."""
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / (sqrt(len(words_a)) * sqrt(len(words_b)))


def split_model_word(word):
    """(numeric parts, non-numeric part) of a model word."""
    return tuple(_NUMBER_RE.findall(word)), _NUMBER_RE.sub("", word)


@lru_cache(maxsize=None)
def _title_components(title_a, title_b):
    """TMWM parts of two titles that do not depend on alpha and beta.

    Returns (cosine, conflict, avg_lv_title, avg_lv_mw). ``conflict`` is True
    if two model words have about the same non-numeric part but a different
    number; ``avg_lv_mw`` is None if no model words match.
    """
    words_a, words_b = set(title_a.split()), set(title_b.split())
    cosine = cosine_sim(words_a, words_b)

    conflict = False
    matching_mw = []
    for x in model_words(title_a):
        num_x, non_x = split_model_word(x)
        for y in model_words(title_b):
            num_y, non_y = split_model_word(y)
            if norm_lv(non_x, non_y) < APPROX_SAME:
                if num_x != num_y:
                    conflict = True
                else:
                    matching_mw.append((x, y))

    avg_lv_title = avg_lv_sim((x, y) for x in words_a for y in words_b)
    avg_lv_mw = avg_lv_sim(matching_mw) if matching_mw else None
    return cosine, conflict, avg_lv_title, avg_lv_mw


# ---------------------------------------------------------------------------
# Key-value pairs
# ---------------------------------------------------------------------------

def kvp_sim(p1, p2, gamma):
    """(avgSim, mwPerc, m) of the key-value pairs of two products.

    Keys with q-gram similarity > gamma match: avgSim is the key-weighted
    average q-gram similarity of their values, and m the number of matches.
    mwPerc is the model-word overlap of the values of the non-matching keys.
    """
    f1, f2 = p1["features"], p2["features"]
    sim = 0.0  # sum of key_sim * value_sim over matching key pairs
    m = 0      # number of matching key pairs
    w = 0.0    # sum of key_sim over matching key pairs
    nmk_1, nmk_2 = dict(f1), dict(f2)  # non-matching key-value pairs

    for key_q, value_q in f1.items():
        for key_r, value_r in f2.items():
            key_sim = calc_sim(key_q, key_r)
            if key_sim > gamma:
                value_sim = calc_sim(value_q, value_r)
                sim += key_sim * value_sim
                m += 1
                w += key_sim
                nmk_1.pop(key_q, None)   # a key can match more than once
                nmk_2.pop(key_r, None)

    avg_sim = sim / w if w > 0 else 0.0
    mw_perc = mw(ex_mw(nmk_1), ex_mw(nmk_2))
    return avg_sim, mw_perc, m


# ---------------------------------------------------------------------------
# Distances for the grid search
# ---------------------------------------------------------------------------

class PairScores:
    """Parameter-free MSM parts of a fixed list of pairs, as numpy arrays.

    ``index`` maps a pair (i, j) to its position. The key-value part is stored
    once per gamma.
    """

    def __init__(self, products, pairs, gammas):
        self.pairs = list(pairs)
        self.index = {pair: k for k, pair in enumerate(self.pairs)}
        self.min_features = np.array([min(len(products[i]["features"]), len(products[j]["features"]))
                                      for i, j in self.pairs], dtype=float)

        comps = [_title_components(products[i]["title"], products[j]["title"]) for i, j in self.pairs]
        self.cosine = np.array([c[0] for c in comps])
        self.conflict = np.array([c[1] for c in comps])
        self.avg_lv_title = np.array([c[2] for c in comps])
        self.has_mw = np.array([c[3] is not None for c in comps])
        self.avg_lv_mw = np.array([c[3] if c[3] is not None else 0.0 for c in comps])

        self.kvp = {}
        for gamma in gammas:
            table = [kvp_sim(products[i], products[j], gamma) for i, j in self.pairs]
            self.kvp[gamma] = tuple(np.array(col, dtype=float) for col in zip(*table))

    def title_sims(self, alpha, beta):
        """TMWM title similarity of all pairs; -1 means no title evidence."""
        sim = COSINE_WEIGHT * self.cosine + (1 - COSINE_WEIGHT) * self.avg_lv_title
        sim = np.where(self.has_mw, MODEL_WORD_WEIGHT * self.avg_lv_mw + (1 - MODEL_WORD_WEIGHT) * sim, sim)
        sim = np.where(sim > beta, sim, -1.0)            # too low: no evidence
        sim = np.where(self.conflict, -1.0, sim)         # conflicting model words
        return np.where(self.cosine > alpha, 1.0, sim)   # cosine above alpha: 1, checked first

    def distances(self, alpha, beta, gamma, mu):
        """Distance 1 - hSim of all pairs."""
        avg_sim, mw_perc, m = self.kvp[gamma]
        title = self.title_sims(alpha, beta)
        theta_1 = np.divide(m, self.min_features, out=np.zeros_like(m), where=self.min_features > 0)
        no_title = theta_1 * avg_sim + (1 - theta_1) * mw_perc
        t1 = (1 - mu) * theta_1
        with_title = t1 * avg_sim + (1 - mu - t1) * mw_perc + mu * title
        return 1 - np.where(title == -1, no_title, with_title)


# ---------------------------------------------------------------------------
# Adapted single-linkage clustering
# ---------------------------------------------------------------------------

def clustering_merges(edges, max_epsilon):
    """Merges (d, i, j) of adapted single-linkage clustering, up to ``max_epsilon``.

    ``edges`` are the finite distances (i, j, d); all other pairs are infinite.
    After a merge, only clusters with a finite distance to both parts stay
    finite neighbours, at the smaller of the two distances. Merge distances
    never decrease, so one run serves every epsilon <= ``max_epsilon``.
    """
    nbr = defaultdict(dict)  # cluster -> {neighbour cluster: finite distance}
    heap = []
    for i, j, d in edges:
        i, j = min(i, j), max(i, j)
        nbr[i][j] = nbr[j][i] = d
        heap.append((d, i, j))
    heapq.heapify(heap)

    merges = []
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > max_epsilon:
            break
        if nbr.get(i, {}).get(j) != d:
            continue  # outdated entry
        n_i, n_j = nbr.pop(i), nbr.pop(j)
        new = {k: min(n_i[k], n_j[k]) for k in n_i.keys() & n_j.keys()}
        for k in n_i:
            if k != j:
                del nbr[k][i]
        for k in n_j:
            if k != i:
                del nbr[k][j]
        nbr[i] = new
        for k, dk in new.items():
            nbr[k][i] = dk
            if dk != n_i[k]:  # unchanged distances already have a heap entry
                heapq.heappush(heap, (dk, min(i, k), max(i, k)))
        merges.append((d, i, j))
    return merges


def cluster_pairs(clusters):
    """All pairs inside the clusters: the predicted duplicates."""
    return {(a, b) for c in clusters for idx, a in enumerate(c) for b in c[idx + 1:]}


def pairs_per_epsilon(merges, epsilons):
    """Dict epsilon -> predicted duplicate pairs, by replaying the merges with d <= epsilon."""
    result = {}
    for eps in sorted(epsilons):
        members = {}
        for d, i, j in merges:
            if d > eps:
                break
            members[i] = members.pop(i, [i]) + members.pop(j, [j])
        result[eps] = cluster_pairs(sorted(c) for c in members.values())
    return result
