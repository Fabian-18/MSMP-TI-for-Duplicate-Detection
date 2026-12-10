"""MSMP product representation (benchmark): model words of the raw titles.

A model word contains both a numeric and a non-numeric part (e.g. 32", 720p,
UN46C6300). The titles are not cleaned.
"""

from msm import model_words


def represent(products):
    """MSMP set of every (raw, uncleaned) product: the model words of its title."""
    return [model_words(p["title"]) for p in products]
