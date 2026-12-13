import io

import pandas as pd
import pytest

from src.config import SAMPLE_MENU_PATH
from src.data_loader import MenuValidationError, read_menu_csv, validate_menu


def test_sample_menu_is_valid_and_big_enough():
    df = read_menu_csv(str(SAMPLE_MENU_PATH))
    assert len(df) >= 50
    assert df["item_id"].is_unique
    assert set(df["veg"]) <= {"Yes", "No"}
    assert df["spice_level"].between(1, 5).all()
    assert (df["price"] > 0).all()
    assert set(df["category"]) <= {"main", "side", "starter", "dessert", "beverage"}


def test_empty_file_gives_clear_error():
    with pytest.raises(MenuValidationError) as exc:
        read_menu_csv(io.StringIO(""))
    assert "empty" in str(exc.value).lower()


def test_header_only_file_is_rejected():
    with pytest.raises(MenuValidationError):
        read_menu_csv(io.StringIO("item_id,dish_name,cuisine,veg,spice_level,price,allergens\n"))


def test_wrong_columns_are_listed():
    with pytest.raises(MenuValidationError) as exc:
        read_menu_csv(io.StringIO("name,cost\nDosa,50\n"))
    assert "item_id" in str(exc.value) and "Missing required column" in str(exc.value)


def test_invalid_values_report_all_problems():
    csv = "item_id,dish_name,cuisine,veg,spice_level,price,allergens\nA1,X,Y,maybe,9,-5,none\nA1,Z,Y,Yes,2,50,none\n"
    with pytest.raises(MenuValidationError) as exc:
        read_menu_csv(io.StringIO(csv))
    text = str(exc.value)
    assert "unique" in text and "veg" in text and "spice_level" in text and "price" in text


def test_blank_allergen_becomes_unknown_and_category_inferred():
    csv = "item_id,dish_name,cuisine,veg,spice_level,price,allergens\nA1,Butter Naan,North Indian,yes,1,60,\n"
    df = read_menu_csv(io.StringIO(csv))
    assert df.loc[0, "allergens"] == "unknown"
    assert df.loc[0, "category"] == "side"
    assert df.loc[0, "veg"] == "Yes"
