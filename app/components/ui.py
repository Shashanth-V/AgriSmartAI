"""Shared look of the app: page styles and small display pieces used by several pages.

Colours, corners and heading sizes are set in .streamlit/config.toml. The styles here only cover
what the theme settings can't, and use see-through colours so they work in light and dark mode.
"""
from __future__ import annotations

from collections.abc import Sequence
from html import escape

import streamlit as st

from agrismart.advisor import Advice
from agrismart.field.weather import Day, describe

CSS = """<style>
.stMainBlockContainer { max-width: 72rem; padding-top: 2.5rem; padding-bottom: 3rem; }
.stTabs [role="tablist"] { gap: 0.25rem; }
.stTabs [role="tab"] { padding: 0.6rem 0.9rem; min-height: 2.75rem; }
.stTabs [role="tab"] p { font-size: 1rem; }
.stTabs [role="tab"][aria-selected="true"] p { font-weight: 650; }
.stMain .stButton button { min-height: 2.75rem; }
.ag-week { display: grid; grid-template-columns: repeat(auto-fit, minmax(6.2rem, 1fr)); gap: 0.5rem; }
.ag-day { border: 1px solid rgba(128, 150, 130, 0.35); border-radius: 0.75rem; padding: 0.7rem 0.4rem;
          text-align: center; line-height: 1.45; }
.ag-day.wet { background: rgba(59, 126, 161, 0.16); }
.ag-day .icon { font-size: 1.7rem; line-height: 1.6; }
.ag-day .temp { font-weight: 650; }
.ag-day .minor { font-size: 0.85rem; opacity: 0.8; }
@media (max-width: 640px) {
  .stMainBlockContainer { padding-left: 1rem; padding-right: 1rem; }
  /* Rows made only of number boxes stay two to a row instead of one long stack. */
  .stHorizontalBlock:has(> .stColumn > .stVerticalBlock > .stElementContainer:only-child > .stMetric) > .stColumn {
    min-width: calc(50% - 0.5rem); flex: 1 1 calc(50% - 0.5rem); }
  .stMetric [data-testid="stMetricValue"] { font-size: 1.5rem; }
  .stMetric [data-testid="stMetricDelta"], .stMetric [data-testid="stMetricDelta"] * {
    white-space: normal; overflow: visible; }
  .ag-week { display: flex; overflow-x: auto; padding-bottom: 0.4rem; }
  .ag-day { flex: 0 0 6.2rem; }
}
</style>"""


def page_styles() -> None:
    st.html(CSS)


def forecast_strip(days: Sequence[Day]) -> None:
    """One small card per day. Days with real rain get a blue tint."""
    cards = []
    for i, d in enumerate(days):
        text, icon = describe(d.weather_code)
        name = "Today" if i == 0 else f"{d.date:%a %d}"
        cards.append(
            f'<div class="ag-day{" wet" if d.rain >= 2 else ""}"><div>{name}</div>'
            f'<div class="icon" aria-hidden="true">{icon}</div>'
            f'<div class="minor">{escape(text)}</div>'
            f'<div class="temp">{d.t_max:.0f}° / {d.t_min:.0f}°</div>'
            f'<div class="minor">💧 {d.rain:.1f} mm<br>{d.rain_chance:.0f}% chance</div></div>')
    st.html(f'<div class="ag-week">{"".join(cards)}</div>')


def advice_card(advice: Advice) -> None:
    with st.container(border=True):
        st.markdown(advice.text)
        st.caption(f"Source: {advice.source}")
