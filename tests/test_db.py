import mongomock
import pytest

from src.config import SAMPLE_MENU_PATH
from src.data_loader import read_menu_csv
from src.db import MongoStore


@pytest.fixture()
def store():
    return MongoStore(client=mongomock.MongoClient(), db_name="test_db")


def test_store_connects_and_creates_indexes(store):
    assert store.available
    assert "file_hash_1" in store.db.menus.index_information()


def test_menu_round_trip_and_dedup(store):
    df = read_menu_csv(str(SAMPLE_MENU_PATH))
    menu_id = store.save_menu(df, "sample")
    assert menu_id and store.save_menu(df, "sample again") == menu_id  # same content -> same document
    assert store.db.menu_items.count_documents({}) == len(df)
    loaded = store.load_menu(menu_id)
    assert len(loaded) == len(df)
    assert list(loaded["item_id"]) == sorted(df["item_id"])
    assert store.list_menus()[0]["rows"] == len(df)


def test_recommendation_log_history_and_feedback(store):
    rec_id = store.log_recommendation({"user_text": "veg under 200", "status": "ok",
                                       "preferences": {"diet": "veg", "max_budget": 200, "allergens": ["nuts"]},
                                       "recommended_ids": ["D001"], "combo_ids": [], "invented_ids": []})
    assert rec_id
    hist = store.history()
    assert len(hist) == 1 and hist.loc[0, "allergens"] == "nuts"
    assert store.save_feedback(rec_id, True)
    assert bool(store.feedback_frame().loc[0, "helpful"]) is True


def test_unavailable_store_degrades_gracefully():
    s = MongoStore(uri=None)
    assert not s.available and s.last_error
    assert s.save_menu(None, "x") is None and s.log_recommendation({}) is None
    assert s.history().empty and s.list_menus() == [] and s.load_menu("abc") is None
