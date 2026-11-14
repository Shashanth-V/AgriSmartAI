"""Smoke tests of the Streamlit page. Load the models, so marked slow."""
from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from agrismart.config import PROJECT_ROOT
from agrismart.field import planner
from agrismart.field.location import Location
from agrismart.field.soil import Soil

pytestmark = pytest.mark.slow
APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def test_app_runs_and_recommends():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception and not at.error
    assert [t.label for t in at.tabs][:4] == ["📍 What to grow", "🍃 Plant health check", "🧪 I have a soil test",
                                             "📊 About the models"]
    next(b for b in at.button if b.label == "Recommend crops").click().run()
    assert not at.exception and not at.error
    assert any(m.label == "Rice" for m in at.metric)


def test_field_tab_with_a_location(monkeypatch, history_factory):
    from test_water_planner import forecast

    for fn in (planner._forecast, planner._history, planner._soil, planner._place, planner._recommend):
        fn.cache_clear()
    monkeypatch.setattr(planner, "_forecast", lambda lat, lon: forecast())
    monkeypatch.setattr(planner, "_history", lambda lat, lon, today: history_factory(end=date.today().isoformat()))
    monkeypatch.setattr(planner, "_soil", lambda lat, lon: Soil("SoilGrids soil map", ph=6.8, clay=30, sand=40,
                                                              silt=30, organic_carbon=0.6, texture_group="medium"))
    monkeypatch.setattr(planner, "_place", lambda lat, lon: "Mandya, Karnataka, India")

    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["field_location"] = Location(12.52, 76.9, "device")
    at.run()
    assert not at.exception and not at.error
    text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(s.value) for s in at.success)
    assert "Mandya" in text and "watering" in text.lower()
    assert any(m.label == "pH" for m in at.metric)
    at.toggle(key="field_irrigated").set_value(True).run()
    assert not at.exception and not at.error
