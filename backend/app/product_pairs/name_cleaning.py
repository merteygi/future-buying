"""Product name normalization for pair_group keys. Edit here when pairing rules change."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

__all__ = ["clean_product_name"]


# -----------------------------
# 1. Text normalization
# -----------------------------


def normalize_text(x):
    """
    Lowercase + remove accents.
    Example:
    crème -> creme
    grün -> grun
    doré -> dore
    weiß -> weiss
    """
    if pd.isna(x):
        return ""

    x = str(x).lower()
    x = x.replace("ß", "ss")
    x = unicodedata.normalize("NFKD", x)
    x = "".join(ch for ch in x if not unicodedata.combining(ch))
    return x


# -----------------------------
# 2. Color vocabulary
# -----------------------------

BASE_COLOR_WORDS = {
    # Dutch
    "zwart", "zwarte",
    "wit", "witte",
    "grijs", "grijze",
    "geel", "gele",
    "groen", "groene",
    "oranje",
    "roze",
    "rood", "rode",
    "blauw", "blauwe",
    "paars", "paarse",
    "bruin", "bruine",
    "beige",
    "goud", "gouden",
    "zilver", "zilveren",
    "koper", "koperen",
    "brons", "bronzen",
    "marine",
    "turquoise", "turkoois",
    "fuchsia",
    "mint",
    "olijf", "olijfgroen",
    "bordeaux",
    "wijnrood",
    "zalm",
    "koraal",
    "antraciet",
    "ecru",
    "ivoor",
    "creme",
    "khaki", "kaki",
    "lila",
    "lavendel",
    "aqua",
    "cyaan",
    "lime", "limoen",
    "petrol",
    "camel",
    "zand",
    "meerkleurig",

    # English
    "black",
    "white",
    "grey", "gray",
    "yellow",
    "green",
    "orange",
    "pink",
    "red",
    "blue",
    "purple",
    "brown",
    "beige",
    "gold", "golden",
    "silver",
    "bronze",
    "copper",
    "navy",
    "teal",
    "turquoise",
    "fuchsia",
    "magenta",
    "mint",
    "olive",
    "burgundy",
    "maroon",
    "coral",
    "salmon",
    "ivory",
    "cream",
    "khaki",
    "tan",
    "sand",
    "taupe",
    "anthracite",
    "charcoal",
    "graphite",
    "platinum",
    "lime",
    "lavender",
    "aqua",
    "cyan",
    "stone",
    "slate",
    "clay",
    "pearl",
    "rose",
    "multi", "multicolor", "multicolour",

    # German
    "schwarz",
    "weiss",
    "grau",
    "gelb",
    "grun",
    "rosa",
    "rot",
    "blau",
    "braun",
    "silber",

    # French
    "noir",
    "blanc", "blanche",
    "gris", "grise",
    "jaune",
    "vert", "verte",
    "rouge",
    "bleu", "bleue",
    "marron",
    "argent",
    "dore",
    "violet", "violette",
}

COLOR_MODIFIERS = {
    "neon",
    "fel",
    "licht",
    "donker",
    "helder",
    "diep",
    "fluo",
    "fluor",
    "fluorescent",
    "pastel",
    "metallic",
    "mat",
    "matte",
    "glanzend",
    "hoogglans",
    "bright",
    "dark",
    "light",
    "deep",
    "pale",
    "soft",
    "hot",
    "cool",
    "warm",
    "electric",
    "vivid",
    "reflective",
    "iridescent",
    "off",
}

BRAND_COLOR_WORDS = {
    "volt",
    "obsidian",
    "crimson",
    "scarlet",
    "royal",
    "laser",
    "jade",
    "emerald",
    "cobalt",
    "azure",
    "indigo",
    "burgundy",
    "maroon",
    "wine",
    "berry",
    "plum",
    "violet",
    "lavender",
    "lilac",
    "grape",
    "denim",
    "ice",
    "glacier",
    "mist",
    "smoke",
    "sail",
    "summit",
    "orewood",
    "sesame",
    "wheat",
    "gum",
    "bone",
    "linen",
    "neutral",
    "natural",
    "desert",
    "mushroom",
    "mocha",
    "espresso",
    "chocolate",
    "coffee",
    "cacao",
    "mahogany",
    "sienna",
    "terracotta",
    "rust",
    "brick",
    "mustard",
    "amber",
    "mango",
    "melon",
    "lemonade",
    "cyber",
    "lagoon",
    "forest",
    "pine",
    "malachite",
    "cargo",
    "army",
    "camo",
    "camouflage",
}

COLOR_WORDS = BASE_COLOR_WORDS | BRAND_COLOR_WORDS

COLOR_PHRASES = {
    "off white",
    "pure platinum",
    "dark smoke grey",
    "dark smoke gray",
    "light smoke grey",
    "light smoke gray",
    "smoke grey",
    "smoke gray",
    "wolf grey",
    "wolf gray",
    "cool grey",
    "cool gray",
    "neutral grey",
    "neutral gray",
    "summit white",
    "sail white",
    "coconut milk",
    "university red",
    "team red",
    "team orange",
    "team yellow",
    "team green",
    "team blue",
    "team navy",
    "game royal",
    "photo blue",
    "laser orange",
    "hyper pink",
    "hyper turquoise",
    "hyper royal",
    "bright crimson",
    "metallic gold",
    "metallic silver",
    "metallic copper",
    "metallic bronze",        
    "gebroken wit", # Dutch    
    "off white", # English    
    "blanc cassé", # French
}


# -----------------------------
# 3. Color helpers
# -----------------------------


def make_phrase_pattern(phrases):
    normalized = [normalize_text(p) for p in phrases]
    normalized = sorted(set(normalized), key=len, reverse=True)

    escaped = [
        re.escape(phrase).replace(r"\ ", r"\s+")
        for phrase in normalized
    ]

    return r"\b(?:" + "|".join(escaped) + r")\b"


COLOR_PHRASE_PATTERN = make_phrase_pattern(COLOR_PHRASES)

COLOR_PARTS = COLOR_WORDS | COLOR_MODIFIERS


def can_be_split_into_color_parts(token):
    """
    Handles compound colors like:
    felgeel
    donkerblauw
    zwartgrijs
    blackwhite
    """
    if not token:
        return False

    n = len(token)
    dp = [False] * (n + 1)
    dp[0] = True

    for i in range(n):
        if not dp[i]:
            continue

        for part in COLOR_PARTS:
            if token.startswith(part, i):
                dp[i + len(part)] = True

    return dp[n]


def is_color_token(token):
    if token in COLOR_WORDS:
        return True

    if token in COLOR_MODIFIERS:
        return True

    if can_be_split_into_color_parts(token):
        return True

    return False


# -----------------------------
# 4. Smart token cleaner
# -----------------------------


def clean_token(token, next_token=None):
    """
    Examples:
    entrada18 -> entrada
    predator24 -> predator
    2019 -> remove
    2019-2020 -> removed earlier
    20242025 -> remove
    1/4 zip -> keep 1/4
    1/4 elsewhere -> remove
    wit / zwart / rood -> remove
    """

    # Keep fractions only before zip
    if re.fullmatch(r"\d+/\d+", token):
        if next_token == "zip":
            return token
        return ""

    # Remove pure numbers
    if re.fullmatch(r"\d+", token):
        return ""

    # Remove combined years like 20192020 or 20242025
    if re.fullmatch(r"(?:19|20)\d{2}(?:19|20)\d{2}", token):
        return ""

    # Keep word part from model names:
    # entrada18 -> entrada
    # predator24 -> predator
    # mercurial360 -> mercurial
    m = re.fullmatch(r"([a-z]{2,})\d+[a-z]*", token)
    if m:
        token = m.group(1)

    # Remove remaining tokens that contain digits
    # Examples: x100, eu44, size9
    if re.search(r"\d", token):
        return ""

    # Remove colors
    if is_color_token(token):
        return ""

    return token


# -----------------------------
# 5. Main cleaner
# -----------------------------


def clean_product_name(series):
    s = series.fillna("").map(normalize_text)

    s = (
        s
        # normalize fractions with spaces:
        # 1 / 4 zip -> 1/4 zip
        .str.replace(r"\b(\d+)\s*/\s*(\d+)\b", r"\1/\2", regex=True)

        # remove year ranges:
        # 2019-2020, 2019/2020, 2019 2020
        .str.replace(r"\b(?:19|20)\d{2}\s*[-/ ]\s*(?:19|20)\d{2}\b", " ", regex=True)

        # remove combined year ranges:
        # 20192020, 20242025
        .str.replace(r"\b(?:19|20)\d{2}(?:19|20)\d{2}\b", " ", regex=True)

        # remove multi-word color phrases first
        .str.replace(COLOR_PHRASE_PATTERN, " ", regex=True)

        # replace separators with spaces,
        # but keep slash because we need 1/4 zip
        .str.replace(r"[-–—_|,+;:()\[\]{}]", " ", regex=True)
        .str.replace(r"[^\w\s/]", " ", regex=True)

        # normalize spaces
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    def clean_text(text):
        tokens = text.split()
        cleaned = []

        for i, token in enumerate(tokens):
            next_token = tokens[i + 1] if i + 1 < len(tokens) else None
            cleaned_token = clean_token(token, next_token)

            if cleaned_token:
                cleaned.append(cleaned_token)

        return " ".join(cleaned)

    return (
        s.apply(clean_text)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
