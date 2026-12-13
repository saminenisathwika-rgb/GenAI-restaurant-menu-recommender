"""Allergen vocabulary shared by the filters, the text safety-net and the UI.

Allergen data ALWAYS comes from the menu file (the ``allergens`` column). We
only normalise spelling variants (e.g. "peanut" -> "nuts") so that a customer
who says "peanut allergy" is matched against a menu that says "nuts".
"""
from __future__ import annotations

import re
from typing import Iterable

# canonical name -> aliases that map to it
ALLERGEN_ALIASES: dict[str, set[str]] = {
    "nuts": {
        "nut", "nuts", "peanut", "peanuts", "groundnut", "groundnuts",
        "tree nut", "tree nuts", "cashew", "cashews", "almond", "almonds",
        "pistachio", "pistachios", "walnut", "walnuts", "hazelnut",
        "hazelnuts", "pine nut", "pine nuts",
    },
    "dairy": {
        "dairy", "milk", "lactose", "cheese", "butter", "ghee", "paneer",
        "curd", "yogurt", "yoghurt", "cream",
    },
    "gluten": {"gluten", "wheat"},
    "egg": {"egg", "eggs"},
    "soy": {"soy", "soya"},
    "fish": {"fish"},
    "shellfish": {"shellfish", "prawn", "prawns", "shrimp", "crab", "lobster"},
    "sesame": {"sesame"},
}

ALLERGEN_CHOICES: list[str] = sorted(ALLERGEN_ALIASES)

_ALIAS_TO_CANON: dict[str, str] = {
    alias: canon for canon, aliases in ALLERGEN_ALIASES.items() for alias in aliases
}

NONE_TOKENS = {"", "none", "nil", "na", "n/a", "nan", "-", "no", "null"}
UNKNOWN_TOKEN = "unknown"


def canonical_allergen(token: str) -> str:
    """Map a free-text allergen to its canonical name (or the cleaned token)."""
    cleaned = re.sub(r"\s+", " ", str(token).strip().lower())
    return _ALIAS_TO_CANON.get(cleaned, cleaned)


def normalise_user_allergens(items: Iterable[str] | None) -> set[str]:
    out: set[str] = set()
    for item in items or []:
        canon = canonical_allergen(item)
        if canon and canon not in NONE_TOKENS:
            out.add(canon)
    return out


def split_menu_allergens(cell: object) -> set[str]:
    """Parse a menu ``allergens`` cell like ``"nuts;dairy"`` into canonical names.

    Returns an empty set for ``none`` and the special marker ``{"unknown"}`` when
    the menu did not say (blank). Unknown is treated as UNSAFE by the filters.
    """
    text = "" if cell is None else str(cell).strip().lower()
    if text == UNKNOWN_TOKEN:
        return {UNKNOWN_TOKEN}
    if text in NONE_TOKENS:
        return set()
    parts = re.split(r"[;,/|]", text)
    return {canonical_allergen(p) for p in parts if p.strip() and p.strip() not in NONE_TOKENS}


# --- free-text safety net -------------------------------------------------
_WORDS = (
    r"tree\s+nuts?|pine\s+nuts?|peanuts?|groundnuts?|cashews?|almonds?|pistachios?|"
    r"walnuts?|hazelnuts?|nuts?|dairy|milk|lactose|gluten|wheat|eggs?|soy|soya|"
    r"sesame|shellfish|prawns?|shrimp|crab|lobster|fish"
)
_CUES = (
    r"no|without|avoid|avoiding|except|allergic\s+to|allergy\s+to|allergic|"
    r"cannot\s+eat|can'?t\s+eat|can\s+not\s+eat|intolerant\s+to|free\s+of"
)
_LIST = rf"(?:{_WORDS})(?:\s*(?:,|and|or|&)\s*(?:{_WORDS}))*"   # e.g. "shellfish and peanuts"
_PATTERN_BEFORE = re.compile(rf"\b(?:{_CUES})\s+(?:\w+\s+){{0,2}}?({_LIST})\b", re.I)
_PATTERN_AFTER = re.compile(rf"\b({_WORDS})[\s-]*(?:allergy|allergic|free|intolerant|intolerance)\b", re.I)
_WORD_RE = re.compile(rf"\b(?:{_WORDS})\b", re.I)


def detect_allergens_in_text(text: str) -> set[str]:
    """Deterministically catch statements like 'no nuts' / 'nut allergy'.

    This is a SAFETY NET on top of the LLM: if the model forgets an allergen the
    customer clearly mentioned, we still add it. Over-excluding is the safe
    direction, so the patterns are deliberately generous.
    """
    found: set[str] = set()
    for pattern in (_PATTERN_BEFORE, _PATTERN_AFTER):
        for match in pattern.finditer(text or ""):
            for word in _WORD_RE.finditer(match.group(1)):
                found.add(canonical_allergen(re.sub(r"\s+", " ", word.group(0))))
    return found
