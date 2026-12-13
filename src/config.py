"""Central configuration.

Secrets are read from ``st.secrets`` first (Streamlit Community Cloud) and then
from environment variables / a local ``.env`` file. Nothing is ever hardcoded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROMPTS_DIR = ROOT_DIR / "prompts"
SAMPLE_MENU_PATH = DATA_DIR / "restaurant_menu.csv"

load_dotenv(ROOT_DIR / ".env")

# Groq retired llama-3.3-70b-versatile on 16 Aug 2026; gpt-oss-120b is Groq's
# recommended replacement. Override with GROQ_MODEL if your account differs.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_DB_NAME = "menu_recommender"
DEFAULT_PROMPT_VERSION = "v2"


def _get_secret(name: str, default: str | None = None) -> str | None:
    """Look in st.secrets, then os.environ. Never raises."""
    try:
        import streamlit as st

        if name in st.secrets:
            value = str(st.secrets[name]).strip()
            if value:
                return value
    except Exception:  # no secrets.toml, or streamlit not running
        pass
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()
    return default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    groq_model: str
    mongodb_uri: str | None
    mongodb_db: str
    prompt_version: str

    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def has_mongo_uri(self) -> bool:
        return bool(self.mongodb_uri)


def get_settings() -> Settings:
    return Settings(
        groq_api_key=_get_secret("GROQ_API_KEY"),
        groq_model=_get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL,
        mongodb_uri=_get_secret("MONGODB_URI"),
        mongodb_db=_get_secret("MONGODB_DB", DEFAULT_DB_NAME) or DEFAULT_DB_NAME,
        prompt_version=_get_secret("PROMPT_VERSION", DEFAULT_PROMPT_VERSION)
        or DEFAULT_PROMPT_VERSION,
    )
