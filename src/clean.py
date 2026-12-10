"""Text normalisation of titles and key-value pairs.

1. Lowercase; remove thousands separators (4,000,000 -> 4000000).
2. Mixed fractions to decimals (28-1/2 -> 28.5).
3. Unify units and glue them to the number: inch, hz, lbs (47 inch -> 47inch).
4. Remove shop names.
5. Remove punctuation, except "." and ":" between digits (69.5inch, 16:9);
   hyphens and slashes inside a word are deleted (lc-90le -> lc90le).

"in" is not mapped to "inch": in this data it mostly means "input".
"""

import re

# --- units -----------------------------------------------------------------
# Each pattern matches a number, optional space or hyphen, then a unit variant.
# Group 1 is the number, which we keep and glue to the normalised unit.
_NUM = r"(\d+(?:\.\d+)?)"
_SEP = r"\s*-?\s*"
_UNIT_PATTERNS = [
    # '"' and "''" have no word boundary after them, so they are a separate case.
    (re.compile(_NUM + _SEP + r"(?:inches|inch)\b"), r"\1inch"),
    (re.compile(_NUM + r"\s*(?:\"|''|”|″)"), r"\1inch"),
    (re.compile(_NUM + _SEP + r"(?:hertz|hz)\b"), r"\1hz"),
    (re.compile(_NUM + _SEP + r"(?:pounds|pound|lbs|lb)\b\.?"), r"\1lbs"),
]
# The same unit words without a number in front of them (e.g. "Size in Inches").
_UNIT_WORDS = [
    (re.compile(r"\binches\b"), "inch"),
    (re.compile(r"\bhertz\b"), "hz"),
    (re.compile(r"\b(?:pounds|pound|lb)\b"), "lbs"),
]

# --- thousands separators --------------------------------------------------
# A comma between a digit and exactly three digits: 4,000,000 -> 4000000.
# (?!\d) makes sure it is exactly three, so a list like "1,2" is not merged.
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

# --- fractions -------------------------------------------------------------
_MIXED_FRACTION = re.compile(r"(\d+)\s*-\s*(\d+)/(\d+)")  # 28-1/2 -> 28.5

# --- shop names ------------------------------------------------------------
_SHOP_NAMES = re.compile(
    r"\b(?:newegg\.com|newegg|best\s*buy|bestbuy\.com|bestbuy|"
    r"amazon\.com|amazon|thenerds\.net|thenerds|the\s+nerds)\b"
)

# --- punctuation -----------------------------------------------------------
# A slash between two numbers separates values (50/60hz -> 50 60hz), so it
# becomes a space; any other hyphen/slash inside a word is deleted (lc-90 -> lc90).
_NUM_SLASH_NUM = re.compile(r"(?<=\d)/(?=\d)")
_INTRA_WORD = re.compile(r"(?<=[a-z0-9])[-/](?=[a-z0-9])")
_NUM_COLON_NUM = re.compile(r"(?<=\d)\s*:\s*(?=\d)")         # 16 : 9 -> 16:9
_LONE_DOT_COLON = re.compile(r"(?<!\d)[.:]|[.:](?!\d)")       # keep 69.5 and 16:9 only
_NON_ALNUM = re.compile(r"[^a-z0-9.:\s]")                     # also drops non-ascii junk
_SPACES = re.compile(r"\s+")


def _fraction_to_decimal(match):
    """Regex callback: "28-1/2" -> "28.5"."""
    whole, num, den = (int(g) for g in match.groups())
    if den == 0:
        return match.group(0)
    return f"{whole + num / den:g}"


def normalise_units(text):
    """Steps 1-3: lowercase, numbers, fractions and units."""
    text = text.lower()
    text = _THOUSANDS.sub("", text)
    text = _MIXED_FRACTION.sub(_fraction_to_decimal, text)
    for pattern, repl in _UNIT_PATTERNS:
        text = pattern.sub(repl, text)
    for pattern, repl in _UNIT_WORDS:
        text = pattern.sub(repl, text)
    return text


def clean_text(text):
    """Steps 1-5 on one string."""
    text = normalise_units(text)
    text = _SHOP_NAMES.sub(" ", text)
    text = _NUM_SLASH_NUM.sub(" ", text)
    text = _INTRA_WORD.sub("", text)
    text = _NUM_COLON_NUM.sub(":", text)
    text = _NON_ALNUM.sub(" ", text)
    text = _LONE_DOT_COLON.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def clean_product(product):
    """Cleaned copy of one product: title, feature keys and feature values."""
    features = {}
    for key, value in product["features"].items():
        features[clean_text(key)] = clean_text(str(value))
    return {**product, "title": clean_text(product["title"]), "features": features}


def clean_products(products):
    """Cleaned copies of all products."""
    return [clean_product(p) for p in products]
