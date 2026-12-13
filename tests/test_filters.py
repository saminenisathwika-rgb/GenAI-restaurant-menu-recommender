import pandas as pd
import pytest

from src.config import SAMPLE_MENU_PATH
from src.data_loader import read_menu_csv, validate_menu
from src.allergens import split_menu_allergens
from src.filters import filter_menu, select_candidates
from src.preferences import Preferences


@pytest.fixture(scope="module")
def menu():
    return read_menu_csv(str(SAMPLE_MENU_PATH))


def test_no_nuts_filter_never_returns_nut_dish(menu):
    res = filter_menu(menu, Preferences(allergens=["nuts"]))
    assert len(res.candidates) > 0
    for cell in res.candidates["allergens"]:
        assert "nuts" not in split_menu_allergens(cell)


def test_peanut_wording_is_treated_as_nuts(menu):
    res = filter_menu(menu, Preferences(allergens=["peanut"]))
    assert not res.candidates["allergens"].str.contains("nuts").any()


def test_veg_and_budget(menu):
    res = filter_menu(menu, Preferences(diet="veg", max_budget=100))
    assert (res.candidates["veg"] == "Yes").all() and (res.candidates["price"] <= 100).all()


def test_vegan_excludes_dairy_and_egg(menu):
    res = filter_menu(menu, Preferences(diet="vegan"))
    for cell in res.candidates["allergens"]:
        assert not (split_menu_allergens(cell) & {"dairy", "egg"})


def test_impossible_budget_gives_explanation_from_pandas(menu):
    res = filter_menu(menu, Preferences(max_budget=10))
    assert res.candidates.empty
    assert "₹10" in res.empty_reason and "Papad" in res.empty_reason  # cheapest dish is ₹30


def test_unknown_allergen_is_excluded_when_user_has_allergy():
    df = validate_menu(pd.DataFrame({
        "item_id": ["1", "2"], "dish_name": ["A", "B"], "cuisine": ["X", "X"], "veg": ["Yes", "Yes"],
        "spice_level": [1, 1], "price": [50, 50], "allergens": ["", "none"]}))
    res = filter_menu(df, Preferences(allergens=["nuts"]))
    assert list(res.candidates["item_id"]) == ["2"]
    assert len(filter_menu(df, Preferences()).candidates) == 2  # no allergy declared -> unknown is fine


def test_soft_filters_are_relaxed_with_notice(menu):
    res = filter_menu(menu, Preferences(diet="veg", cuisines=["Italian"], spice="hot"))
    assert not res.candidates.empty
    assert res.notices  # hot Italian veg is rare -> relaxed


def test_unknown_cuisine_is_ignored_with_notice(menu):
    res = filter_menu(menu, Preferences(cuisines=["Japanese"]))
    assert len(res.candidates) == len(menu) and res.notices


def test_candidate_cap(menu):
    cands = select_candidates(menu, Preferences())
    assert cands.groupby("category").size().max() <= 6
