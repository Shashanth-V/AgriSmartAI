"""AgriSmart AI web app. Run with the start script, or: streamlit run app/streamlit_app.py

This file only wires the page together. All ML and business logic lives in the
`agrismart` package (src/agrismart); the UI pieces live in app/components.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "app"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import streamlit as st  # noqa: E402

from components import crop_page, disease_page, field_page, models_page, sidebar, ui  # noqa: E402
from components.errors import safe_section  # noqa: E402

st.set_page_config(page_title="AgriSmart AI", page_icon="🌱", layout="wide",
                   initial_sidebar_state="collapsed")
ui.page_styles()

safe_section("sidebar", sidebar.render)
st.title("🌱 AgriSmart AI")
st.caption("What to grow and when to water from just your location, plant disease checks from a photo, "
           "and an AI farming advisor.")
field_tab, disease_tab, crop_tab, models_tab = st.tabs(
    ["📍 What to grow", "🍃 Plant health check", "🧪 I have a soil test", "📊 About the models"])
with field_tab:
    safe_section("field tab", field_page.render)
with disease_tab:
    safe_section("disease tab", disease_page.render)
with crop_tab:
    safe_section("crop tab", crop_page.render)
with models_tab:
    safe_section("models tab", models_page.render)
st.divider()
st.caption("AgriSmart AI gives general guidance only. Check important decisions with a local agricultural expert.")
