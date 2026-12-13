"""Headless run of the real Streamlit app (app.py) with a scripted fake Groq client."""
import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest


class FakeGroq:
    def __init__(self, api_key, model, *a, **k):
        self.model = model

    def complete_json(self, system, user, *, temperature=0.0):
        if "CANDIDATE_DISHES" in user:
            cands = json.loads(user.split("CANDIDATE_DISHES:")[1].strip().splitlines()[0])
            mains = [c for c in cands if c["category"] == "main"]
            sides = [c for c in cands if c["category"] == "side"]
            recs = [{"item_id": c["item_id"], "reason": "Great fit."} for c in cands[:2]] + [{"item_id": "ZZZ-FAKE", "reason": "invented"}]
            combo = {"main_item_id": mains[0]["item_id"], "side_item_id": sides[0]["item_id"], "reason": "Nice pair."} if mains and sides else None
            return {"recommendations": recs, "combo": combo}
        return {"diet": "veg", "max_budget": 300, "spice": "mild", "cuisines": [], "allergens": []}


def test_full_ui_flow(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.delenv("MONGODB_URI", raising=False)
    monkeypatch.setattr("src.llm.GroqLLM", FakeGroq)

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("Upload a CSV" in i.value for i in at.info)

    at.button[0].click().run()                       # "Use the sample menu"
    assert not at.exception
    assert any("Menu loaded" in s.value for s in at.success)

    at.text_area(key="user_text").set_value("Vegetarian, no nuts, under 300 rupees").run()
    next(b for b in at.button if "Understand" in b.label).click().run()
    assert not at.exception, at.exception

    next(b for b in at.button if "Find dishes" in b.label).click().run()
    assert not at.exception, at.exception
    result = at.session_state["result"]
    assert result.status == "ok" and len(result.dishes) == 3
    assert "ZZZ-FAKE" in result.invented_ids                    # invented dish blocked
    assert all(d.veg == "Yes" and d.price <= 300 and "nuts" not in d.allergens for d in result.dishes)
    assert result.combo is None or result.combo.total_price <= 300
