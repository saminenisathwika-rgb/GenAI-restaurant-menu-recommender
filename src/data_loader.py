"""CSV loading + validation. Produces a clean DataFrame or a clear error."""
from __future__ import annotations

import re
from typing import IO

import pandas as pd

from .allergens import NONE_TOKENS, UNKNOWN_TOKEN

REQUIRED_COLUMNS = ["item_id", "dish_name", "cuisine", "veg", "spice_level", "price", "allergens"]
VALID_CATEGORIES = ["main", "side", "starter", "dessert", "beverage"]
PROMPT_COLUMNS = ["item_id", "dish_name", "cuisine", "category", "veg", "spice_level", "price"]

_YES = {"yes", "y", "true", "1", "veg", "vegetarian"}
_NO = {"no", "n", "false", "0", "non-veg", "nonveg", "non veg", "non-vegetarian"}


class MenuValidationError(Exception):
    """Raised when the uploaded file is not a usable menu."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("\n".join(problems))


def read_menu_csv(source: str | IO) -> pd.DataFrame:
    """Read a CSV from a path or file-like object with friendly errors."""
    try:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise MenuValidationError(["The file is empty - upload a CSV that has a header row and dishes."])
    except UnicodeDecodeError:
        raise MenuValidationError(["The file is not UTF-8 text. Please save it as 'CSV UTF-8' and upload again."])
    except pd.errors.ParserError as exc:
        raise MenuValidationError([f"The file could not be parsed as CSV: {exc}"])
    except Exception as exc:  # pragma: no cover - defensive
        raise MenuValidationError([f"Could not read the file: {exc}"])
    return validate_menu(df)


def infer_category(dish_name: str) -> str:
    """Heuristic used only when the CSV has no ``category`` column."""
    name = dish_name.lower()
    rules = [
        ("dessert", ["gulab", "payasam", "ice cream", "tiramisu", "brownie", "fruit salad", "halwa", "kheer", "jalebi"]),
        ("beverage", ["coffee", "chai", "tea", "lassi", "soda", "juice", "shake", "lime", "buttermilk"]),
        ("side", ["naan", "roti", "chapati", "raita", "papad", "chutney", "fries", "garlic bread",
                  "rasam", "pickle", "steamed rice", "jeera rice", "plain rice"]),
        ("starter", ["soup", "manchurian", "spring roll", "momo", "tikka", "vada", "chilli", "salad",
                     "kebab", "65", "bonda", "pakora", "potato"]),
    ]
    for category, words in rules:
        if any(w in name for w in words):
            return category
    return "main"


def validate_menu(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate + normalise. Raises ``MenuValidationError`` with ALL problems found."""
    if raw is None or raw.empty:
        raise MenuValidationError(["The file has no dishes - it is empty."])

    df = raw.copy()
    df.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise MenuValidationError([
            f"Missing required column(s): {', '.join(missing)}.",
            f"Columns found: {', '.join(df.columns)}.",
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}.",
        ])

    problems: list[str] = []
    for col in df.columns:  # everything is treated as text first, then converted explicitly
        df[col] = df[col].fillna("").astype(str).str.strip()

    # item_id / dish_name
    if (df["item_id"] == "").any():
        problems.append("Some rows have an empty item_id.")
    dup = df.loc[df["item_id"].duplicated(keep=False) & (df["item_id"] != ""), "item_id"].unique()
    if len(dup):
        problems.append(f"item_id must be unique. Duplicates: {', '.join(map(str, dup[:10]))}.")
    if (df["dish_name"] == "").any():
        problems.append("Some rows have an empty dish_name.")
    if (df["cuisine"] == "").any():
        problems.append("Some rows have an empty cuisine.")

    # veg -> Yes / No
    veg_norm = df["veg"].str.lower().map(lambda v: "Yes" if v in _YES else ("No" if v in _NO else None))
    if veg_norm.isna().any():
        bad = sorted(set(df.loc[veg_norm.isna(), "veg"]))[:5]
        problems.append(f"veg must be Yes or No. Invalid values: {bad}.")
    df["veg"] = veg_norm

    # spice_level 1-5
    spice = pd.to_numeric(df["spice_level"], errors="coerce")
    if spice.isna().any() or ((spice < 1) | (spice > 5)).any():
        problems.append("spice_level must be a number between 1 and 5 in every row.")
    df["spice_level"] = spice

    # price > 0
    price = pd.to_numeric(df["price"].str.replace(r"[₹,]|rs\.?|inr", "", regex=True, case=False), errors="coerce")
    if price.isna().any() or (price <= 0).any():
        problems.append("price must be a positive number (INR) in every row.")
    df["price"] = price

    if problems:
        raise MenuValidationError(problems)

    df["spice_level"] = df["spice_level"].astype(int)
    if (df["price"] % 1 == 0).all():
        df["price"] = df["price"].astype(int)

    # allergens: blank => "unknown" (treated as unsafe), "none" => none
    def _norm_allergen(cell: str) -> str:
        text = str(cell).strip().lower()
        if text == "":
            return UNKNOWN_TOKEN
        if text in NONE_TOKENS:
            return "none"
        return ";".join(p.strip() for p in re.split(r"[;,/|]", text) if p.strip())

    df["allergens"] = df["allergens"].map(_norm_allergen)

    # category (optional column)
    if "category" in df.columns:
        cat = df["category"].str.lower().str.strip()
        needs = ~cat.isin(VALID_CATEGORIES)
        cat = cat.where(~needs, df["dish_name"].map(infer_category))
    else:
        cat = df["dish_name"].map(infer_category)
    df["category"] = cat

    ordered = REQUIRED_COLUMNS + ["category"]
    extras = [c for c in df.columns if c not in ordered]
    return df[ordered + extras].reset_index(drop=True)
