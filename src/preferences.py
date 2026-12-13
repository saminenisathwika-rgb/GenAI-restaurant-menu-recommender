"""Customer preferences: schema, sanitising LLM JSON, and deterministic safety nets."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .allergens import detect_allergens_in_text, normalise_user_allergens

DIET_VALUES = ["any", "veg", "non-veg", "vegan"]
SPICE_VALUES = ["any", "mild", "medium", "hot"]
# spice word -> inclusive (min, max) on the menu's 1-5 scale
SPICE_RANGES = {"mild": (1, 2), "medium": (2, 4), "hot": (4, 5)}
MAX_BUDGET_CAP = 100_000


@dataclass
class Preferences:
    diet: str = "any"
    max_budget: float | None = None
    spice: str = "any"
    cuisines: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def spice_range(self) -> tuple[int, int] | None:
        return SPICE_RANGES.get(self.spice)

    def effective_allergens(self) -> set[str]:
        """User allergens plus those implied by a vegan diet (approximation)."""
        allergens = normalise_user_allergens(self.allergens)
        if self.diet == "vegan":
            allergens |= {"dairy", "egg"}
        return allergens


# ---------------------------------------------------------------- sanitising
def _to_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"\d[\d,]*\.?\d*", str(value))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def _norm_diet(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-")
    if "non" in text:
        return "non-veg"
    if "vegan" in text:
        return "vegan"
    if text in {"veg", "vegetarian", "pure veg", "pure-veg"}:
        return "veg"
    return "any"


def _norm_spice(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        level = int(round(value))
        return "mild" if level <= 2 else ("medium" if level == 3 else "hot")
    text = str(value or "").strip().lower()
    if text in {"mild", "low", "not spicy", "light"}:
        return "mild"
    if text in {"medium", "moderate", "med"}:
        return "medium"
    if text in {"hot", "high", "spicy", "very spicy", "extra spicy"}:
        return "hot"
    if text.isdigit():
        return _norm_spice(int(text))
    return "any"


def _norm_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[;,]", value)
    if not isinstance(value, (list, tuple, set)):
        return []
    seen: dict[str, None] = {}
    for item in value:
        text = re.sub(r"\s+", " ", str(item).strip())
        if text and text.lower() not in {"none", "any", "null", "n/a"}:
            seen.setdefault(text, None)
    return list(seen)


def sanitize_preferences(raw: dict | None) -> Preferences:
    """Turn (possibly messy) LLM JSON into a valid ``Preferences`` object."""
    raw = raw if isinstance(raw, dict) else {}
    budget = _to_number(raw.get("max_budget", raw.get("budget")))
    if budget is not None and (budget <= 0 or budget > MAX_BUDGET_CAP):
        budget = None
    allergens = sorted(normalise_user_allergens(_norm_list(raw.get("allergens"))))
    return Preferences(
        diet=_norm_diet(raw.get("diet")),
        max_budget=budget,
        spice=_norm_spice(raw.get("spice", raw.get("spice_level"))),
        cuisines=_norm_list(raw.get("cuisines", raw.get("cuisine"))),
        allergens=allergens,
    )


# ---------------------------------------------------------- safety nets
_BUDGET_PATTERNS = [
    re.compile(r"(?:₹|rs\.?|inr|rupees?)\s*(\d[\d,]*)", re.I),
    re.compile(r"(\d[\d,]*)\s*(?:₹|rs\b\.?|rupees?|inr|bucks)", re.I),
    re.compile(r"(?:under|below|within|upto|up\s+to|less\s+than|max(?:imum)?|budget(?:\s+of|\s+is)?)\s*(\d[\d,]*)", re.I),
]


def reconcile_with_text(prefs: Preferences, text: str) -> Preferences:
    """Cross-check LLM output with the original sentence.

    * allergens mentioned like "no nuts"/"nut allergy" are ALWAYS added
    * diet / budget are only filled in when the LLM left them empty
    """
    text = text or ""
    allergens = normalise_user_allergens(prefs.allergens) | detect_allergens_in_text(text)

    diet = prefs.diet
    if diet == "any":
        if re.search(r"\bnon[\s-]?veg(?:etarian)?\b", text, re.I):
            diet = "non-veg"
        elif re.search(r"\bvegan\b", text, re.I):
            diet = "vegan"
        elif re.search(r"\b(?:pure[\s-]?)?veg(?:etarian)?\b", text, re.I):
            diet = "veg"

    budget = prefs.max_budget
    if budget is None:
        for pattern in _BUDGET_PATTERNS:
            match = pattern.search(text)
            if match:
                candidate = _to_number(match.group(1))
                if candidate and 0 < candidate <= MAX_BUDGET_CAP:
                    budget = candidate
                    break

    return Preferences(
        diet=diet,
        max_budget=budget,
        spice=prefs.spice,
        cuisines=list(prefs.cuisines),
        allergens=sorted(allergens),
    )


def match_cuisines(requested: list[str], menu_cuisines: list[str]) -> list[str]:
    """Map free-text cuisines (e.g. 'south indian food') onto the menu's own names."""
    matched: list[str] = []
    for want in requested:
        w = want.lower()
        for have in menu_cuisines:
            h = have.lower()
            if (h in w or w in h) and have not in matched:
                matched.append(have)
    return matched
