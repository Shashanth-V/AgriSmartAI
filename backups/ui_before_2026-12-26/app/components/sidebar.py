"""Sidebar: which advisor source is active, and where to configure it."""
from __future__ import annotations

import streamlit as st

from agrismart import __version__
from components.resources import advisor


def render() -> None:
    with st.sidebar:
        st.header("AI advisor")
        sources = advisor().source_names
        st.write("Using: " + (" → ".join(sources + ["Template"]) if sources else "Template advice (no AI model set)"))
        st.caption("Paste API keys or an Ollama model name into the `.env` file in the project folder, then restart "
                   "the app. If an AI service fails, the app quietly uses template advice.")
        st.divider()
        st.caption("Weather: Open-Meteo. Soil: ISRIC SoilGrids. Crop needs: FAO EcoCrop. Place names: "
                   "OpenStreetMap. The 'What to grow' tab needs an internet connection.")
        st.caption("AgriSmart AI gives general guidance only. "
                   "Check important decisions with a local agricultural expert.")
        st.caption(f"Version {__version__}")
