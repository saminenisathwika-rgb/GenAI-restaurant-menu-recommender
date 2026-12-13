from src.allergens import detect_allergens_in_text, split_menu_allergens
from src.preferences import Preferences, reconcile_with_text, sanitize_preferences


def test_sanitize_messy_llm_json():
    p = sanitize_preferences({"diet": "Vegetarian", "max_budget": "₹ 1,200", "spice": 1,
                              "cuisines": "South Indian, Chinese", "allergens": ["Peanuts", "milk"]})
    assert p.diet == "veg" and p.max_budget == 1200 and p.spice == "mild"
    assert p.cuisines == ["South Indian", "Chinese"]
    assert p.allergens == ["dairy", "nuts"]


def test_sanitize_garbage_returns_defaults():
    p = sanitize_preferences({"diet": 5, "max_budget": -10, "spice": "??", "cuisines": 3, "allergens": None})
    assert p == Preferences()
    assert sanitize_preferences(None) == Preferences()


def test_non_veg_is_not_confused_with_veg():
    assert sanitize_preferences({"diet": "non-veg"}).diet == "non-veg"
    p = reconcile_with_text(Preferences(), "I want a non veg dish")
    assert p.diet == "non-veg"


def test_text_safety_net_catches_allergen_phrases():
    assert detect_allergens_in_text("no nuts please") == {"nuts"}
    assert detect_allergens_in_text("I have a peanut allergy") == {"nuts"}
    assert detect_allergens_in_text("I am allergic to shellfish and peanuts") == {"shellfish", "nuts"}
    assert detect_allergens_in_text("no eggs, no nuts") == {"egg", "nuts"}
    assert detect_allergens_in_text("gluten-free and dairy free") == {"gluten", "dairy"}
    assert detect_allergens_in_text("I love egg curry, nothing spicy") == set()


def test_reconcile_adds_missing_allergen_and_budget():
    p = reconcile_with_text(Preferences(), "nut allergy, something under 350")
    assert "nuts" in p.allergens and p.max_budget == 350


def test_allergen_aliases_match_menu_cells():
    assert split_menu_allergens("nuts;dairy") == {"nuts", "dairy"}
    assert split_menu_allergens("Peanut, Milk") == {"nuts", "dairy"}
    assert split_menu_allergens("none") == set()
    assert split_menu_allergens("unknown") == {"unknown"}
