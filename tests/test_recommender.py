import pytest

from src.allergens import split_menu_allergens
from src.config import SAMPLE_MENU_PATH
from src.data_loader import read_menu_csv
from src.filters import filter_menu, select_candidates
from src.llm import LLMError, LLMOutputError, parse_json_object
from src.preferences import Preferences
from src.recommender import extract_preferences, recommend

from .fakes import FakeLLM


@pytest.fixture(scope="module")
def menu():
    return read_menu_csv(str(SAMPLE_MENU_PATH))


def ids_with(menu, allergen):
    return [r["item_id"] for _, r in menu.iterrows() if allergen in split_menu_allergens(r["allergens"])]


def test_invented_dishes_are_rejected_and_replaced(menu):
    prefs = Preferences(diet="veg", max_budget=300)
    llm = FakeLLM({"recommendations": [{"item_id": "D999", "reason": "made up"},
                                       {"item_id": "FAKE", "reason": "made up"}], "combo": None},
                  {"recommendations": [{"item_id": "D888", "reason": "still made up"}], "combo": None})
    res = recommend(menu, prefs, "veg under 300", llm)
    assert res.status == "ok" and len(res.dishes) == 3
    assert set(res.invented_ids) >= {"D999", "FAKE", "D888"}
    assert all(d.item_id in set(menu["item_id"]) for d in res.dishes)
    assert all(d.source == "filter" for d in res.dishes)


def test_nut_dish_returned_by_llm_is_blocked(menu):
    nut_id = ids_with(menu, "nuts")[0]
    prefs = Preferences(allergens=["nuts"])
    llm = FakeLLM({"recommendations": [{"item_id": nut_id, "reason": "tasty"}], "combo": None},
                  {"recommendations": [{"item_id": nut_id, "reason": "tasty"}], "combo": None})
    res = recommend(menu, prefs, "no nuts", llm)
    shown = {d.item_id for d in res.dishes} | ({res.combo.main.item_id, res.combo.side.item_id} if res.combo else set())
    assert nut_id not in shown
    assert nut_id in res.filtered_out_ids
    for i in shown:
        assert "nuts" not in split_menu_allergens(menu.set_index("item_id").loc[i, "allergens"])


def test_llm_only_receives_filtered_candidates_not_whole_csv(menu):
    prefs = Preferences(allergens=["nuts"], diet="veg")
    llm = FakeLLM({"recommendations": [], "combo": None}, {"recommendations": [], "combo": None})
    recommend(menu, prefs, "veg no nuts", llm)
    prompt = llm.calls[0][1]
    for nut_id in ids_with(menu, "nuts"):
        assert f'"{nut_id}"' not in prompt          # blocked dishes never reach the model
    assert "allergens" not in prompt.split("CANDIDATE_DISHES:")[1]  # only needed columns
    assert prompt.count('"item_id"') <= 30


def test_valid_ai_answer_is_used_and_prices_come_from_pandas(menu):
    prefs = Preferences(diet="veg", max_budget=400)
    cands = select_candidates(filter_menu(menu, prefs).candidates, prefs)
    mains = list(cands[cands["category"] == "main"]["item_id"])
    side = cands[cands["category"] == "side"].iloc[0]
    chosen = mains[:3]
    llm = FakeLLM(
        {"recommendations": [{"item_id": i, "reason": f"Reason {i}."} for i in chosen],
         "combo": {"main_item_id": mains[0], "side_item_id": side["item_id"], "reason": "Classic pair.", "price": 1}})
    res = recommend(menu, prefs, "veg", llm)
    assert [d.item_id for d in res.dishes] == chosen
    by_id = menu.set_index("item_id")
    assert res.dishes[0].price == by_id.loc[chosen[0], "price"] and res.dishes[0].source == "ai"
    expected_total = by_id.loc[mains[0], "price"] + side["price"]
    assert res.combo and res.combo.total_price == expected_total and res.combo.source == "ai"  # AI's fake "price": 1 ignored


def test_combo_over_budget_is_replaced_by_valid_fallback(menu):
    prefs = Preferences(max_budget=200)
    cands = select_candidates(filter_menu(menu, prefs).candidates, prefs)
    ids = list(cands["item_id"])[:3]
    llm = FakeLLM({"recommendations": [{"item_id": i, "reason": "x"} for i in ids],
                   "combo": {"main_item_id": ids[0], "side_item_id": ids[0], "reason": "bad"}})
    res = recommend(menu, prefs, "cheap", llm)
    assert res.combo is not None and res.combo.total_price <= 200 and res.combo.source == "filter"
    assert res.combo.main.category == "main" and res.combo.side.category == "side"


def test_impossible_budget_never_calls_llm(menu):
    llm = FakeLLM()
    res = recommend(menu, Preferences(max_budget=10), "super cheap", llm)
    assert res.status == "no_match" and not llm.calls and "cheapest" in res.message


def test_api_error_is_reported_not_raised(menu):
    res = recommend(menu, Preferences(), "anything", FakeLLM(LLMError("Groq rate limit reached.")))
    assert res.status == "llm_error" and "rate limit" in res.message and res.matched is not None


def test_garbage_ai_output_falls_back_to_filtered_dishes(menu):
    res = recommend(menu, Preferences(diet="veg"), "veg", FakeLLM({"unexpected": 1}, {"recommendations": "nope"}))
    assert res.status == "ok" and len(res.dishes) == 3 and all(d.source == "filter" for d in res.dishes)


def test_extract_preferences_applies_safety_nets(menu):
    llm = FakeLLM({"diet": "any", "max_budget": None, "spice": "any", "cuisines": [], "allergens": []})
    prefs, raw = extract_preferences("I have a nut allergy, vegetarian, under Rs 350", menu, llm)
    assert prefs.allergens == ["nuts"] and prefs.diet == "veg" and prefs.max_budget == 350
    assert "South Indian" in llm.calls[0][1]  # menu cuisines given to the model


def test_parse_json_object_variants():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! {"a": 2} hope that helps') == {"a": 2}
    for bad in ["", "no json", "{broken", "[1,2]"]:
        with pytest.raises(LLMOutputError):
            parse_json_object(bad)
