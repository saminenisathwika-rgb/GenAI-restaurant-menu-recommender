"""Prompt loading. All prompts live as plain text files in ``prompts/``."""
from __future__ import annotations

import re

from .config import PROMPTS_DIR


def load_prompt(name: str) -> tuple[str, str]:
    """Return ``(system, user_template)`` from ``prompts/<name>.txt``."""
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8")
    match = re.search(r"\[SYSTEM\]\s*(.*?)\s*\[USER\]\s*(.*)\Z", text, re.S)
    if not match:
        raise ValueError(f"Prompt {name!r} must contain [SYSTEM] and [USER] sections")
    return match.group(1).strip(), match.group(2).strip()


def render(template: str, **values: str) -> str:
    """Replace ``{{KEY}}`` placeholders (JSON braces in prompts are left alone)."""
    out = template
    for key, value in values.items():
        out = out.replace("{{" + key.upper() + "}}", str(value))
    return out
