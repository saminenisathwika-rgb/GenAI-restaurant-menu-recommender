"""Load the sample menu into MongoDB and print what was stored.

    python scripts/seed_mongodb.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SAMPLE_MENU_PATH, get_settings  # noqa: E402
from src.data_loader import read_menu_csv  # noqa: E402
from src.db import MongoStore  # noqa: E402


def main() -> None:
    settings = get_settings()
    store = MongoStore(settings.mongodb_uri, settings.mongodb_db)
    if not store.available:
        sys.exit(f"MongoDB is not available: {store.last_error}")
    menu = read_menu_csv(str(SAMPLE_MENU_PATH))
    menu_id = store.save_menu(menu, "restaurant_menu.csv (sample)")
    print(f"Connected to database '{settings.mongodb_db}'")
    print(f"Menu stored with id {menu_id}")
    print(f"menus: {store.db.menus.count_documents({})}  ·  menu_items: {store.db.menu_items.count_documents({})}")


if __name__ == "__main__":
    main()
