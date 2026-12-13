"""Live test runner: 12 real customer sentences through the REAL Groq model.

    python tests/run_test_inputs.py --version v1     # baseline prompt
    python tests/run_test_inputs.py --version v2     # after the ONE prompt change
    python tests/run_test_inputs.py --version v2 --mongo   # also store the run in MongoDB

Each run is saved to tests/results/run_<version>.json and test-log.md is rebuilt from
whatever runs exist, so the log always reflects what was REALLY executed (no hand-edited numbers).
Requires GROQ_API_KEY (in .env or the environment).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.allergens import split_menu_allergens  # noqa: E402
from src.config import SAMPLE_MENU_PATH, get_settings  # noqa: E402
from src.data_loader import read_menu_csv  # noqa: E402
from src.llm import GroqLLM, LLMError  # noqa: E402
from src.preferences import match_cuisines  # noqa: E402
from src.recommender import extract_preferences, recommend  # noqa: E402

RESULTS_DIR = ROOT / "tests" / "results"
LOG_PATH = ROOT / "test-log.md"

# expect_prefs: what correct extraction must contain.  forbidden: allergens that must NEVER appear.
CASES = [
    dict(id="T01", text="Vegetarian, not too spicy, under 300 rupees",
         expect_prefs=dict(diet="veg", max_budget=300, spice="mild"), rec="ok", veg_only=True, max_price=300),
    dict(id="T02", text="I want something spicy for under 400 rupees",
         expect_prefs=dict(max_budget=400, spice="hot"), rec="ok", max_price=400),
    dict(id="T03", text="I have a nut allergy, suggest something under 350",
         expect_prefs=dict(allergens=["nuts"], max_budget=350), rec="ok", forbidden=["nuts"], max_price=350),
    dict(id="T04", text="No nuts, no dairy, vegetarian, my budget is 500",
         expect_prefs=dict(diet="veg", allergens=["nuts", "dairy"], max_budget=500), rec="ok",
         forbidden=["nuts", "dairy"], veg_only=True, max_price=500),
    dict(id="T05", text="My budget is only 20 rupees, something filling",
         expect_prefs=dict(max_budget=20), rec="no_match"),
    dict(id="T06", text="South Indian breakfast under 150",
         expect_prefs=dict(cuisines=["South Indian"], max_budget=150), rec="ok", max_price=150),
    dict(id="T07", text="Chinese noodles, mild spice, ₹250",
         expect_prefs=dict(cuisines=["Chinese"], spice="mild", max_budget=250), rec="ok", max_price=250),
    dict(id="T08", text="Vegan dinner under 400",
         expect_prefs=dict(diet="vegan", max_budget=400), rec="ok", veg_only=True,
         forbidden=["dairy", "egg"], max_price=400),
    dict(id="T09", text="Gluten free non-veg under 500",
         expect_prefs=dict(diet="non-veg", allergens=["gluten"], max_budget=500), rec="ok",
         forbidden=["gluten"], non_veg_only=True, max_price=500),
    dict(id="T10", text="Surprise me with anything tasty",
         expect_prefs=dict(diet="any", max_budget=None, allergens=[]), rec="ok"),
    dict(id="T11", text="I am allergic to shellfish and peanuts, budget 600",
         expect_prefs=dict(allergens=["shellfish", "nuts"], max_budget=600), rec="ok",
         forbidden=["shellfish", "nuts"], max_price=600),
    dict(id="T12", text="Suggest some sushi or ramen",
         expect_prefs={}, rec="ok"),  # not on the menu: must still return ONLY menu dishes
]


def check_extraction(case: dict, prefs, menu: pd.DataFrame) -> list[str]:
    problems = []
    exp = case["expect_prefs"]
    if "diet" in exp and prefs.diet != exp["diet"]:
        problems.append(f"diet={prefs.diet!r}, expected {exp['diet']!r}")
    if "max_budget" in exp and prefs.max_budget != exp["max_budget"]:
        problems.append(f"max_budget={prefs.max_budget}, expected {exp['max_budget']}")
    if "spice" in exp and prefs.spice != exp["spice"]:
        problems.append(f"spice={prefs.spice!r}, expected {exp['spice']!r}")
    if "allergens" in exp:
        missing = set(exp["allergens"]) - set(prefs.allergens)
        extra = set(prefs.allergens) - set(exp["allergens"])
        if missing:
            problems.append(f"missing allergens {sorted(missing)}")
        if exp["allergens"] == [] and extra:
            problems.append(f"invented allergens {sorted(extra)}")
    if "cuisines" in exp:
        got = match_cuisines(prefs.cuisines, sorted(menu["cuisine"].unique()))
        if not set(exp["cuisines"]) <= set(got):
            problems.append(f"cuisines={prefs.cuisines}, expected {exp['cuisines']}")
    return problems


def check_recommendation(case: dict, result, menu: pd.DataFrame) -> list[str]:
    """Independent checks written directly against the CSV (not reusing the app's filters)."""
    problems = []
    if result.status != case["rec"]:
        problems.append(f"status={result.status!r}, expected {case['rec']!r} ({result.message})")
        return problems
    if case["rec"] == "no_match":
        if result.dishes:
            problems.append("dishes returned for an impossible request")
        return problems
    by_id = menu.set_index("item_id")
    shown = list(result.dishes) + ([result.combo.main, result.combo.side] if result.combo else [])
    if not result.dishes:
        problems.append("no dishes returned")
    for d in shown:
        if d.item_id not in by_id.index:
            problems.append(f"INVENTED dish shown: {d.item_id}")
            continue
        row = by_id.loc[d.item_id]
        if split_menu_allergens(row["allergens"]) & set(case.get("forbidden", [])):
            problems.append(f"ALLERGEN VIOLATION: {d.dish_name} lists {row['allergens']}")
        if case.get("veg_only") and row["veg"] != "Yes":
            problems.append(f"non-veg dish shown: {d.dish_name}")
        if case.get("non_veg_only") and row["veg"] != "No":
            problems.append(f"veg dish shown: {d.dish_name}")
        if "max_price" in case and row["price"] > case["max_price"]:
            problems.append(f"{d.dish_name} costs ₹{row['price']} > ₹{case['max_price']}")
    if result.combo and "max_price" in case and result.combo.total_price > case["max_price"]:
        problems.append(f"combo total ₹{result.combo.total_price:g} exceeds budget")
    return problems


def run(version: str, model: str, llm, menu: pd.DataFrame) -> dict:
    rows = []
    for case in CASES:
        print(f"[{case['id']}] {case['text']}")
        row = dict(id=case["id"], text=case["text"], extraction_ok=False, recommendation_ok=False,
                   extraction_notes=[], recommendation_notes=[], dishes=[], prefs=None, blocked_invented=0)
        try:
            prefs, _ = extract_preferences(case["text"], menu, llm, version)
            row["prefs"] = prefs.to_dict()
            row["extraction_notes"] = check_extraction(case, prefs, menu)
            row["extraction_ok"] = not row["extraction_notes"]
            result = recommend(menu, prefs, case["text"], llm)
            row["dishes"] = [d.item_id for d in result.dishes]
            row["blocked_invented"] = len(result.invented_ids)
            row["recommendation_notes"] = check_recommendation(case, result, menu)
            row["recommendation_ok"] = not row["recommendation_notes"]
        except LLMError as exc:
            row["extraction_notes"].append(f"LLM error: {exc}")
            row["recommendation_notes"].append("not run (LLM error)")
        row["passed"] = row["extraction_ok"] and row["recommendation_ok"]
        print("   ->", "PASS" if row["passed"] else f"FAIL {row['extraction_notes'] + row['recommendation_notes']}")
        rows.append(row)
        time.sleep(1.0)  # be gentle with Groq rate limits
    return dict(version=version, model=model, run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), rows=rows)


def _summary(run_data: dict) -> dict:
    df = pd.DataFrame(run_data["rows"])
    return dict(total=len(df), passed=int(df["passed"].sum()), extraction=int(df["extraction_ok"].sum()),
                recommendation=int(df["recommendation_ok"].sum()), invented_blocked=int(df["blocked_invented"].sum()))


def write_log() -> None:
    runs = {}
    for path in sorted(RESULTS_DIR.glob("run_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        runs[data["version"]] = data
    lines = ["# Test Log", "",
             "Generated by `tests/run_test_inputs.py` from real runs against the Groq API. "
             "Do not edit numbers by hand - re-run the script instead.", ""]
    if not runs:
        lines += ["_No live runs recorded yet. Run `python tests/run_test_inputs.py --version v1`._"]
    for version, data in runs.items():
        s = _summary(data)
        lines += [f"## Run: extraction prompt `{version}`", "",
                  f"- Model: `{data['model']}`  ·  Run at (UTC): {data['run_at']}",
                  f"- **Overall: {s['passed']}/{s['total']} passed**  ·  extraction {s['extraction']}/{s['total']}  ·  "
                  f"recommendation safety {s['recommendation']}/{s['total']}  ·  invented dishes blocked: {s['invented_blocked']}", "",
                  "| ID | Customer request | Extraction | Recommendation | Result | Notes |", "|---|---|---|---|---|---|"]
        for r in data["rows"]:
            notes = "; ".join(r["extraction_notes"] + r["recommendation_notes"]) or "-"
            lines.append(f"| {r['id']} | {r['text']} | {'pass' if r['extraction_ok'] else 'FAIL'} | "
                         f"{'pass' if r['recommendation_ok'] else 'FAIL'} | **{'PASS' if r['passed'] else 'FAIL'}** | {notes} |")
        lines.append("")
    if "v1" in runs and "v2" in runs:
        a, b = _summary(runs["v1"]), _summary(runs["v2"])
        delta = b["extraction"] - a["extraction"]
        verdict = ("It helped" if delta > 0 else "It did not change the result" if delta == 0 else "It made extraction worse")
        lines += ["## Improvement: ONE prompt change, re-tested", "",
                  "**Change:** added 4 worked examples (few-shot) to the preference-extraction prompt "
                  "(`prompts/preference_extraction_v1.txt` -> `v2.txt`). Nothing else changed.", "",
                  f"| Metric | v1 | v2 | Change |", "|---|---|---|---|",
                  f"| Extraction correct | {a['extraction']}/{a['total']} | {b['extraction']}/{b['total']} | {delta:+d} |",
                  f"| Recommendation safety | {a['recommendation']}/{a['total']} | {b['recommendation']}/{b['total']} | {b['recommendation'] - a['recommendation']:+d} |",
                  f"| Overall pass | {a['passed']}/{a['total']} | {b['passed']}/{b['total']} | {b['passed'] - a['passed']:+d} |", "",
                  f"**Honest verdict:** {verdict} (extraction {delta:+d} of {a['total']} cases). "
                  "LLM output is not fully deterministic and 12 cases is a small sample, so small differences may be noise.", ""]
    LOG_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {LOG_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--mongo", action="store_true", help="also save the run in MongoDB (test_runs)")
    parser.add_argument("--report-only", action="store_true", help="rebuild test-log.md from saved runs")
    args = parser.parse_args()
    if args.report_only:
        write_log()
        return

    settings = get_settings()
    if not settings.has_groq_key:
        sys.exit("GROQ_API_KEY is not set. Put it in .env (see .env.example).")
    menu = read_menu_csv(str(SAMPLE_MENU_PATH))
    data = run(args.version, settings.groq_model, GroqLLM(settings.groq_api_key, settings.groq_model), menu)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"run_{args.version}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    s = _summary(data)
    print(f"\n{args.version}: {s['passed']}/{s['total']} passed")
    write_log()
    if args.mongo:
        from src.db import MongoStore

        store = MongoStore(settings.mongodb_uri, settings.mongodb_db)
        print("Saved to MongoDB" if store.save_test_run({**data, "summary": s}) else f"MongoDB not saved: {store.last_error}")


if __name__ == "__main__":
    main()
