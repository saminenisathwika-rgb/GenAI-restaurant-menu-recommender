"""MongoDB persistence (PyMongo).

Collections
-----------
menus            one document per uploaded menu (name, sha256 hash, row count, upload time)
menu_items       one document per dish, linked to a menu by ``menu_id``
recommendations  every request: preferences, filter trace, recommended ids, blocked ids
feedback         thumbs up/down linked to a recommendation
test_runs        results of tests/run_test_inputs.py (pass / fail per test case)

The app keeps working if MongoDB is unavailable: every method catches PyMongo
errors, records ``last_error`` and returns a safe default.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

try:  # pymongo is a hard requirement, but import errors should not crash the UI
    from bson import ObjectId
    from bson.errors import InvalidId
    from pymongo import ASCENDING, DESCENDING, MongoClient
    from pymongo.errors import PyMongoError
except ImportError:  # pragma: no cover
    MongoClient = None  # type: ignore
    PyMongoError = Exception  # type: ignore
    InvalidId = Exception  # type: ignore
    ObjectId = None  # type: ignore

from .data_loader import validate_menu


def _now() -> datetime:
    return datetime.now(timezone.utc)


def menu_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


class MongoStore:
    def __init__(self, uri: str | None = None, db_name: str = "menu_recommender",
                 client: Any = None, timeout_ms: int = 4000):
        self.db_name = db_name
        self.available = False
        self.last_error: str | None = None
        self._client = client
        self.db = None

        if client is None:
            if not uri:
                self.last_error = "MONGODB_URI is not set."
                return
            if MongoClient is None:
                self.last_error = "pymongo is not installed."
                return
            try:
                kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": timeout_ms, "appname": "menu-recommender"}
                try:
                    import certifi  # fixes TLS CA problems on some hosts (e.g. Streamlit Cloud)

                    kwargs["tlsCAFile"] = certifi.where()
                except ImportError:
                    pass
                self._client = MongoClient(uri, **kwargs)
            except PyMongoError as exc:
                self.last_error = f"Invalid MongoDB settings: {exc}"
                return
            except Exception as exc:
                self.last_error = f"Invalid MongoDB URI: {exc}"
                return

        try:
            self._client.admin.command("ping")
            self.db = self._client[db_name]
            self._ensure_indexes()
            self.available = True
        except Exception as exc:  # noqa: BLE001 - surface any connection problem
            self.last_error = f"Could not connect to MongoDB: {type(exc).__name__}"
            self.available = False

    # ------------------------------------------------------------------ setup
    def _ensure_indexes(self) -> None:
        self.db.menus.create_index([("file_hash", ASCENDING)], unique=True)
        self.db.menu_items.create_index([("menu_id", ASCENDING), ("item_id", ASCENDING)], unique=True)
        self.db.recommendations.create_index([("created_at", DESCENDING)])
        self.db.feedback.create_index([("recommendation_id", ASCENDING)])

    def _guard(self) -> bool:
        return self.available and self.db is not None

    # ------------------------------------------------------------------ menus
    def save_menu(self, df: pd.DataFrame, name: str) -> str | None:
        """Store a validated menu once (deduplicated by content hash). Returns menu_id."""
        if not self._guard():
            return None
        try:
            digest = menu_hash(df)
            existing = self.db.menus.find_one({"file_hash": digest})
            if existing:
                return str(existing["_id"])
            menu_id = self.db.menus.insert_one(
                {"name": name, "file_hash": digest, "rows": int(len(df)), "uploaded_at": _now()}
            ).inserted_id
            items = json.loads(df.to_json(orient="records", force_ascii=False))
            for item in items:
                item["menu_id"] = menu_id
            if items:
                self.db.menu_items.insert_many(items)
            return str(menu_id)
        except PyMongoError as exc:
            self.last_error = f"save_menu failed: {type(exc).__name__}"
            return None

    def list_menus(self, limit: int = 20) -> list[dict]:
        if not self._guard():
            return []
        try:
            docs = self.db.menus.find().sort("uploaded_at", DESCENDING).limit(limit)
            return [{"id": str(d["_id"]), "name": d.get("name", "menu"), "rows": d.get("rows", 0),
                     "uploaded_at": d.get("uploaded_at")} for d in docs]
        except PyMongoError as exc:
            self.last_error = f"list_menus failed: {type(exc).__name__}"
            return []

    def load_menu(self, menu_id: str) -> pd.DataFrame | None:
        if not self._guard():
            return None
        try:
            items = list(self.db.menu_items.find({"menu_id": ObjectId(menu_id)}, {"_id": 0, "menu_id": 0}))
        except (PyMongoError, InvalidId) as exc:
            self.last_error = f"load_menu failed: {type(exc).__name__}"
            return None
        if not items:
            return None
        return validate_menu(pd.DataFrame(items).astype(str)).sort_values("item_id").reset_index(drop=True)

    # -------------------------------------------------------- recommendations
    def log_recommendation(self, doc: dict[str, Any]) -> str | None:
        if not self._guard():
            return None
        try:
            record = {**doc, "created_at": _now()}
            return str(self.db.recommendations.insert_one(record).inserted_id)
        except PyMongoError as exc:
            self.last_error = f"log_recommendation failed: {type(exc).__name__}"
            return None

    def history(self, limit: int = 100) -> pd.DataFrame:
        columns = ["created_at", "user_text", "status", "recommended_ids", "combo_ids", "invented_ids", "model", "prompt_version"]
        if not self._guard():
            return pd.DataFrame(columns=columns)
        try:
            docs = list(self.db.recommendations.find().sort("created_at", DESCENDING).limit(limit))
        except PyMongoError as exc:
            self.last_error = f"history failed: {type(exc).__name__}"
            return pd.DataFrame(columns=columns)
        rows = []
        for d in docs:
            prefs = d.get("preferences", {}) or {}
            rows.append({
                "id": str(d["_id"]),
                "created_at": d.get("created_at"),
                "user_text": d.get("user_text", ""),
                "diet": prefs.get("diet"),
                "max_budget": prefs.get("max_budget"),
                "allergens": ", ".join(prefs.get("allergens", []) or []),
                "status": d.get("status"),
                "recommended_ids": ", ".join(d.get("recommended_ids", []) or []),
                "combo_ids": ", ".join(d.get("combo_ids", []) or []),
                "invented_ids": ", ".join(d.get("invented_ids", []) or []),
                "model": d.get("model"),
                "prompt_version": d.get("prompt_version"),
            })
        return pd.DataFrame(rows)

    # --------------------------------------------------------------- feedback
    def save_feedback(self, recommendation_id: str, helpful: bool, comment: str = "") -> bool:
        if not self._guard() or not recommendation_id:
            return False
        try:
            self.db.feedback.insert_one({
                "recommendation_id": recommendation_id,
                "helpful": bool(helpful),
                "comment": comment[:500],
                "created_at": _now(),
            })
            return True
        except PyMongoError as exc:
            self.last_error = f"save_feedback failed: {type(exc).__name__}"
            return False

    def feedback_frame(self) -> pd.DataFrame:
        if not self._guard():
            return pd.DataFrame(columns=["helpful"])
        try:
            return pd.DataFrame(list(self.db.feedback.find({}, {"_id": 0})))
        except PyMongoError:
            return pd.DataFrame(columns=["helpful"])

    # -------------------------------------------------------------- test runs
    def save_test_run(self, doc: dict[str, Any]) -> bool:
        if not self._guard():
            return False
        try:
            self.db.test_runs.insert_one({**doc, "created_at": _now()})
            return True
        except PyMongoError as exc:
            self.last_error = f"save_test_run failed: {type(exc).__name__}"
            return False
