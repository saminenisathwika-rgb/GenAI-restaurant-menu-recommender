"""Pandas-only filtering. This runs BEFORE the AI sees anything.

Hard constraints (never relaxed):  diet, allergens, budget
Soft constraints (relaxed with a notice if they leave too few dishes): spice, cuisine
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .allergens import UNKNOWN_TOKEN, split_menu_allergens
from .preferences import Preferences, match_cuisines

MIN_DISHES_FOR_SOFT_FILTER = 3
MAX_PER_CATEGORY = 6


@dataclass
class FilterResult:
    candidates: pd.DataFrame
    trace: list[tuple[str, int]] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    empty_reason: str | None = None


def row_violates_allergens(allergen_cell: object, forbidden: set[str]) -> bool:
    """True if a menu row must be EXCLUDED for a customer with these allergens.

    Unknown allergen info (blank cell) is treated as unsafe when the customer
    declared any allergy.
    """
    if not forbidden:
        return False
    present = split_menu_allergens(allergen_cell)
    if UNKNOWN_TOKEN in present:
        return True
    return bool(present & forbidden)


def _diet_mask(df: pd.DataFrame, prefs: Preferences) -> pd.Series:
    if prefs.diet in ("veg", "vegan"):
        return df["veg"] == "Yes"
    if prefs.diet == "non-veg":
        return df["veg"] == "No"
    return pd.Series(True, index=df.index)


def apply_hard_filters(menu: pd.DataFrame, prefs: Preferences) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Diet -> allergens -> budget, recording how many dishes survive each step."""
    trace = [("Dishes in menu", len(menu))]

    df = menu[_diet_mask(menu, prefs)]
    label = {"veg": "After diet filter (veg)", "vegan": "After diet filter (vegan)",
             "non-veg": "After diet filter (non-veg)"}.get(prefs.diet)
    if label:
        trace.append((label, len(df)))

    forbidden = prefs.effective_allergens()
    if forbidden:
        bad = df["allergens"].map(lambda cell: row_violates_allergens(cell, forbidden)).astype(bool)
        df = df[~bad]
        trace.append((f"After allergen filter ({', '.join(sorted(forbidden))})", len(df)))

    if prefs.max_budget is not None:
        df = df[df["price"] <= prefs.max_budget]
        trace.append((f"After budget filter (<= ₹{prefs.max_budget:g})", len(df)))

    return df, trace


def explain_empty(menu: pd.DataFrame, prefs: Preferences) -> str:
    """Human-readable reason why nothing matched (numbers come from pandas)."""
    no_budget = Preferences(**{**prefs.to_dict(), "max_budget": None})
    without_budget, _ = apply_hard_filters(menu, no_budget)
    if without_budget.empty:
        return ("No dish on this menu matches your diet and allergen needs. "
                "Try removing an allergen or changing the diet.")
    if prefs.max_budget is not None:
        cheapest = without_budget.loc[without_budget["price"].idxmin()]
        return (f"No dish fits a budget of ₹{prefs.max_budget:g}. The cheapest dish matching your "
                f"diet and allergen needs is {cheapest['dish_name']} at ₹{cheapest['price']:g}.")
    return "No dishes matched your preferences."


def _spice_gap(spice: pd.Series, prefs: Preferences) -> pd.Series:
    rng = prefs.spice_range
    if rng is None:
        return pd.Series(0, index=spice.index)
    lo, hi = rng
    return (lo - spice).clip(lower=0) + (spice - hi).clip(lower=0)


def filter_menu(menu: pd.DataFrame, prefs: Preferences) -> FilterResult:
    strict, trace = apply_hard_filters(menu, prefs)
    if strict.empty:
        return FilterResult(strict, trace, [], explain_empty(menu, prefs))

    current = strict
    notices: list[str] = []

    rng = prefs.spice_range
    if rng is not None:
        spicy = current[current["spice_level"].between(*rng)]
        if len(spicy) >= min(MIN_DISHES_FOR_SOFT_FILTER, len(current)):
            current = spicy
            trace.append((f"After spice filter ({prefs.spice})", len(current)))
        else:
            notices.append(f"Only {len(spicy)} dish(es) matched '{prefs.spice}' spice, so other spice levels were included.")

    if prefs.cuisines:
        wanted = match_cuisines(prefs.cuisines, sorted(menu["cuisine"].unique()))
        if wanted:
            cuisine_df = current[current["cuisine"].isin(wanted)]
            if len(cuisine_df) >= min(MIN_DISHES_FOR_SOFT_FILTER, len(current)):
                current = cuisine_df
                trace.append((f"After cuisine filter ({', '.join(wanted)})", len(current)))
            else:
                notices.append(f"Only {len(cuisine_df)} dish(es) matched cuisine {', '.join(wanted)}, so other cuisines were included.")
        else:
            notices.append(f"Cuisine '{', '.join(prefs.cuisines)}' is not on this menu, so all cuisines were considered.")

    return FilterResult(current, trace, notices)


def select_candidates(df: pd.DataFrame, prefs: Preferences, per_category: int = MAX_PER_CATEGORY) -> pd.DataFrame:
    """Cap what is sent to the LLM: best spice fit first, <= N per category."""
    shuffled = df.sample(frac=1, random_state=42)  # deterministic variety across cuisines
    shuffled = shuffled.assign(_gap=_spice_gap(shuffled["spice_level"], prefs))
    ranked = shuffled.sort_values("_gap", kind="stable")
    capped = ranked.groupby("category", sort=False).head(per_category)
    return capped.drop(columns="_gap").sort_values("item_id").reset_index(drop=True)
