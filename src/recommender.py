"""The recommendation pipeline.

    free text --LLM--> preferences (JSON) --sanitise + text safety-net--> Preferences
    Preferences --pandas hard filters--> safe dishes --pandas cap--> candidates
    candidates --LLM--> 3 dishes + combo (item_ids only)
    LLM output --validate every id / budget with pandas--> cards shown to the user

Defence in depth for the CRITICAL rule (no invented dishes, strict allergens):
  1. allergens are filtered with pandas BEFORE the LLM is called
  2. the LLM only sees the safe candidates, never the full menu
  3. every id the LLM returns must be one of those candidates (else rejected)
  4. a final pandas re-check runs on the ids that will actually be displayed
  5. all prices / totals come from the CSV via pandas, never from the LLM
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .data_loader import PROMPT_COLUMNS
from .filters import apply_hard_filters, filter_menu, select_candidates
from .llm import JSONLLM, LLMError
from .preferences import Preferences, reconcile_with_text, sanitize_preferences
from .prompts import load_prompt, render

NUM_DISHES = 3
MAX_ATTEMPTS = 2
CATEGORY_RANK = {"main": 0, "starter": 1, "side": 2, "dessert": 3, "beverage": 4}


@dataclass
class DishCard:
    item_id: str
    dish_name: str
    cuisine: str
    category: str
    veg: str
    spice_level: int
    price: float
    allergens: str
    reason: str
    source: str = "ai"  # "ai" or "filter" (auto-selected when the AI gave too few valid dishes)


@dataclass
class Combo:
    main: DishCard
    side: DishCard
    total_price: float
    reason: str
    source: str = "ai"


@dataclass
class RecommendationResult:
    status: str = "ok"  # ok | no_match | llm_error
    message: str = ""
    dishes: list[DishCard] = field(default_factory=list)
    combo: Combo | None = None
    notices: list[str] = field(default_factory=list)
    trace: list[tuple[str, int]] = field(default_factory=list)
    candidate_ids: list[str] = field(default_factory=list)
    invented_ids: list[str] = field(default_factory=list)      # not in the menu at all
    filtered_out_ids: list[str] = field(default_factory=list)  # in the menu but blocked by filters
    matched: pd.DataFrame | None = None                         # every dish that passed the filters

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "message": self.message,
            "recommended_ids": [d.item_id for d in self.dishes],
            "combo_ids": [self.combo.main.item_id, self.combo.side.item_id] if self.combo else [],
            "combo_total": float(self.combo.total_price) if self.combo else None,
            "combo_source": self.combo.source if self.combo else None,
            "candidate_count": len(self.candidate_ids),
            "invented_ids": self.invented_ids,
            "filtered_out_ids": self.filtered_out_ids,
            "filter_trace": [{"step": s, "count": int(c)} for s, c in self.trace],
            "notices": self.notices,
        }


# ------------------------------------------------------------------ helpers
def _clean_reason(value: Any, fallback: str) -> str:
    text = " ".join(str(value or "").split())
    if not text:
        return fallback
    return text if len(text) <= 220 else text[:217].rstrip() + "..."


def _card(row: pd.Series, reason: str, source: str = "ai") -> DishCard:
    return DishCard(
        item_id=str(row["item_id"]),
        dish_name=str(row["dish_name"]),
        cuisine=str(row["cuisine"]),
        category=str(row["category"]),
        veg=str(row["veg"]),
        spice_level=int(row["spice_level"]),
        price=float(row["price"]),
        allergens=str(row["allergens"]),
        reason=reason,
        source=source,
    )


def _candidates_json(cands: pd.DataFrame) -> str:
    return cands[PROMPT_COLUMNS].to_json(orient="records", force_ascii=False)


def _safe_ids(menu: pd.DataFrame, ids: list[str], prefs: Preferences) -> set[str]:
    """Independent final check with the same pandas filters used before the AI."""
    subset = menu[menu["item_id"].isin(ids)]
    safe, _ = apply_hard_filters(subset, prefs)
    return set(safe["item_id"])


# ------------------------------------------------------- preference extraction
def extract_preferences(
    user_text: str, menu: pd.DataFrame, llm: JSONLLM, version: str = "v2"
) -> tuple[Preferences, dict]:
    """LLM -> JSON -> validated Preferences. Returns (prefs, raw_llm_json)."""
    system, user_tpl = load_prompt(f"preference_extraction_{version}")
    cuisines = ", ".join(sorted(menu["cuisine"].unique()))
    user = render(user_tpl, cuisines=cuisines, user_text=user_text.strip())
    raw = llm.complete_json(system, user, temperature=0.0)
    prefs = reconcile_with_text(sanitize_preferences(raw), user_text)
    return prefs, raw


# ----------------------------------------------------------------- combo logic
def _validate_ai_combo(cands: pd.DataFrame, raw_combo: Any, prefs: Preferences) -> tuple[pd.Series, pd.Series, str] | None:
    if not isinstance(raw_combo, dict):
        return None
    main_id = str(raw_combo.get("main_item_id", "")).strip()
    side_id = str(raw_combo.get("side_item_id", "")).strip()
    by_id = cands.set_index("item_id", drop=False)
    if main_id not in by_id.index or side_id not in by_id.index or main_id == side_id:
        return None
    main, side = by_id.loc[main_id], by_id.loc[side_id]
    if main["category"] != "main" or side["category"] != "side":
        return None
    if prefs.max_budget is not None and (main["price"] + side["price"]) > prefs.max_budget:
        return None
    return main, side, _clean_reason(raw_combo.get("reason"), "A balanced main and side.")


def _fallback_combo(cands: pd.DataFrame, prefs: Preferences, preferred_main_ids: set[str]) -> tuple[pd.Series, pd.Series, str] | None:
    mains = cands[cands["category"] == "main"]
    sides = cands[cands["category"] == "side"]
    if mains.empty or sides.empty:
        return None
    pairs = mains.merge(sides, how="cross", suffixes=("_m", "_s"))
    pairs["total"] = pairs["price_m"] + pairs["price_s"]
    if prefs.max_budget is not None:
        pairs = pairs[pairs["total"] <= prefs.max_budget]
    if pairs.empty:
        return None
    pairs = pairs.assign(_pref=pairs["item_id_m"].isin(preferred_main_ids))
    best = pairs.sort_values(["_pref", "total"], ascending=[False, False], kind="stable").iloc[0]
    main = cands.set_index("item_id", drop=False).loc[best["item_id_m"]]
    side = cands.set_index("item_id", drop=False).loc[best["item_id_s"]]
    return main, side, "A main and side that fit your budget and filters."


# -------------------------------------------------------------------- recommend
def recommend(
    menu: pd.DataFrame,
    prefs: Preferences,
    user_text: str,
    llm: JSONLLM,
    n_dishes: int = NUM_DISHES,
) -> RecommendationResult:
    # 1) hard + soft filters in pandas, BEFORE the AI
    fres = filter_menu(menu, prefs)
    result = RecommendationResult(trace=list(fres.trace), notices=list(fres.notices))
    if fres.candidates.empty:
        result.status, result.message = "no_match", fres.empty_reason or "No dishes matched."
        return result
    result.matched = fres.candidates

    # 2) only a capped, minimal slice goes to the LLM
    cands = select_candidates(fres.candidates, prefs)
    cand_ids = set(cands["item_id"])
    menu_ids = set(menu["item_id"])
    result.candidate_ids = sorted(cand_ids)
    n = min(n_dishes, len(cands))

    system, user_tpl = load_prompt("recommendation_v1")
    base_user = render(
        user_tpl,
        n=str(n),
        user_text=user_text.strip() or "(no free text - use the preferences)",
        preferences=json.dumps(prefs.to_dict(), ensure_ascii=False),
        candidates=_candidates_json(cands),
        extra="",
    )

    accepted: dict[str, str] = {}
    combo_raw: Any = None
    extra = ""
    for attempt in range(MAX_ATTEMPTS):
        user = base_user + extra
        try:
            raw = llm.complete_json(system, user, temperature=0.2 if attempt else 0.0)
        except LLMError as exc:
            if accepted:
                break
            result.status, result.message = "llm_error", str(exc)
            return result

        for item in raw.get("recommendations") or []:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("item_id", "")).strip()
            if not item_id:
                continue
            if item_id in cand_ids:
                accepted.setdefault(item_id, _clean_reason(item.get("reason"), "Matches your preferences."))
            elif item_id in menu_ids:
                if item_id not in result.filtered_out_ids:
                    result.filtered_out_ids.append(item_id)
            elif item_id not in result.invented_ids:
                result.invented_ids.append(item_id)
        if combo_raw is None:
            combo_raw = raw.get("combo")

        if len(accepted) >= n:
            break
        extra = (
            "\n\nIMPORTANT: your previous answer was missing valid dishes. Use ONLY item_id values from "
            f"CANDIDATE_DISHES: {sorted(cand_ids)}. Return exactly {n} different dishes."
        )

    # 3) keep only ids that survive an independent pandas re-check
    ordered_ids = list(accepted)[:n]
    safe = _safe_ids(menu, ordered_ids, prefs)
    ordered_ids = [i for i in ordered_ids if i in safe]

    by_id = menu.set_index("item_id", drop=False)
    dishes = [_card(by_id.loc[i], accepted[i]) for i in ordered_ids]

    # 4) top-up with real, filtered dishes if the AI gave too few valid ones
    if len(dishes) < n:
        pool = cands[~cands["item_id"].isin(ordered_ids)].copy()
        pool["_rank"] = pool["category"].map(CATEGORY_RANK).fillna(9)
        for _, row in pool.sort_values(["_rank", "item_id"]).head(n - len(dishes)).iterrows():
            dishes.append(_card(by_id.loc[row["item_id"]], "Matches your diet, budget and allergen filters.", "filter"))
        result.notices.append("The AI returned fewer valid dishes than requested, so some were picked from your filtered menu.")
    if result.invented_ids:
        result.notices.append(f"Blocked {len(result.invented_ids)} dish(es) the AI made up that are not on the menu.")
    if result.filtered_out_ids:
        result.notices.append(f"Blocked {len(result.filtered_out_ids)} dish(es) that did not pass your diet/allergen/budget filters.")
    result.dishes = dishes

    # 5) combo (main + side) validated with pandas, with a deterministic fallback
    combo_parts = _validate_ai_combo(cands, combo_raw, prefs)
    source = "ai"
    if combo_parts is None:
        combo_parts = _fallback_combo(cands, prefs, {d.item_id for d in dishes})
        source = "filter"
    if combo_parts is not None:
        main, side, reason = combo_parts
        if _safe_ids(menu, [main["item_id"], side["item_id"]], prefs) == {main["item_id"], side["item_id"]}:
            result.combo = Combo(
                main=_card(main, reason, source),
                side=_card(side, reason, source),
                total_price=float(main["price"] + side["price"]),
                reason=reason,
                source=source,
            )
            if source == "filter":
                result.notices.append("The combo was picked by the app (the AI's combo was missing or invalid).")
    if result.combo is None:
        limit = f" within ₹{prefs.max_budget:g}" if prefs.max_budget is not None else ""
        result.notices.append(f"No main + side combo was possible{limit} with your filters.")

    result.status = "ok"
    return result
