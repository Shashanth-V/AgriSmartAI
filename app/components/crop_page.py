"""Crop Recommendation tab."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from agrismart.config import CROP_LOW_CONFIDENCE
from agrismart.crop import CROP_FIELDS, check_inputs
from components import ui
from components.resources import crop_advice, crop_recommender, crop_training_ranges

RESULT_KEY = "crop_result"
SOIL_KEYS = ("N", "P", "K", "ph")   # the rest are weather readings


def _inputs(ranges: dict[str, tuple[float, float]]) -> dict[str, float]:
    st.subheader("Soil and climate readings")
    st.caption("Enter the values from your soil test card and local weather. Each box only accepts realistic "
               "numbers. No soil test? Use the 'What to grow' tab: it needs only your location.")
    soil_col, weather_col = st.columns(2)
    soil_box, weather_box = (c.container(border=True, height="stretch") for c in (soil_col, weather_col))
    soil_box.markdown("**From your soil test card**")
    weather_box.markdown("**Local weather**")
    soil_cols = soil_box.columns(2)
    values, soil_seen = {}, 0
    for field in CROP_FIELDS.values():
        lo, hi = ranges[field.key]
        if field.key in SOIL_KEYS:
            box = soil_cols[soil_seen % 2]
            soil_seen += 1
        else:
            box = weather_box
        value = box.number_input(
            f"{field.label} ({field.unit})", min_value=float(field.min), max_value=float(field.max),
            value=float(field.default), step=float(field.step), key=f"crop_{field.key}",
            help=f"Allowed: {field.min:g} to {field.max:g}. The model learned from {lo:g} to {hi:g}.",
        )
        values[field.key] = float(field.default if value is None else value)
    return values


def render() -> None:
    recommender, error = crop_recommender()
    if error:
        st.error(error)
        return

    ranges = crop_training_ranges()
    values = _inputs(ranges)
    for warning in check_inputs(values, ranges):
        st.warning(warning)

    if st.button("Recommend crops", type="primary"):
        suggestions = recommender.recommend(values)
        st.session_state[RESULT_KEY] = (tuple((s.crop, s.confidence) for s in suggestions), dict(values))

    if RESULT_KEY not in st.session_state:
        return
    crops, used = st.session_state[RESULT_KEY]
    if used != values:
        st.info("You changed the readings. Click **Recommend crops** again to update the results below.")

    st.subheader("Top 3 crops")
    for col, (crop, confidence) in zip(st.columns(len(crops)), crops, strict=True):
        with col.container(border=True):
            st.metric(crop.title(), f"{confidence:.0%}")
            st.progress(min(max(confidence, 0.0), 1.0))
    if crops[0][1] < CROP_LOW_CONFIDENCE:
        st.warning("No crop is a clear match for these readings, so treat these suggestions with caution.")

    left, right = st.columns(2)
    with left:
        st.subheader("What the model looks at most")
        st.bar_chart(pd.Series(recommender.feature_importance()).sort_values(), horizontal=True)
    with right:
        st.subheader("AI advisor")
        with st.spinner("Getting advice..."):
            advice = crop_advice(crops, tuple(sorted(used.items())))
        ui.advice_card(advice)
