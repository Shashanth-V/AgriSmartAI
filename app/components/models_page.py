"""'About the models' tab: which models were compared, how they scored, and why each one was picked."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agrismart.config import CROP_COMPARISON_PATH, CROP_METRICS_PATH, DISEASE_CLASSES_PATH, DISEASE_COMPARISON_PATH


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _pct(x) -> str:
    return "" if x is None else f"{x:.1%}"


def _disease() -> None:
    st.subheader("🍃 Plant disease model")
    meta, comparison = _read(DISEASE_CLASSES_PATH), _read(DISEASE_COMPARISON_PATH)
    if meta and "test" in meta:
        st.markdown(f"In use: **{meta.get('backbone', 'MobileNetV2')}**, {len(meta['classes'])} classes, "
                    f"trained {meta.get('trained_on', '')}.")
        cols = st.columns(3)
        cols[0].metric("Lab photos (test)", _pct(meta["test"]["lab"]["accuracy"]), border=True)
        cols[1].metric("Field photos (test)", _pct(meta["test"]["field"]["accuracy"]), border=True)
        cols[2].metric("Right answer in top 3 (field)", _pct(meta["test"]["field"]["top3_accuracy"]), border=True)
        prev = meta.get("previous_model")
        if prev:
            st.markdown(f"**Against the previous model**, on test photos of the {prev['classes']} classes it knew:")
            st.dataframe(pd.DataFrame([
                {"Photos": "Lab", "Previous": _pct(prev["lab"]["previous_accuracy"]),
                 "New": _pct(prev["lab"]["new_accuracy"]), "Count": prev["lab"]["n"]},
                {"Photos": "Field", "Previous": _pct(prev["field"]["previous_accuracy"]),
                 "New": _pct(prev["field"]["new_accuracy"]), "Count": prev["field"]["n"]},
            ]), hide_index=True)
        safety = meta.get("safety_check_test")
        if safety:
            st.markdown("**Safety checks on test photos** (share of each kind of photo given each answer):")
            names = {"ok": "Diagnosed", "unsure": "Marked unsure", "not_supported": "Not a known leaf",
                     "not_plant": "Not a plant"}
            rows = [{"Photos": k.replace("_", " ").capitalize(), "Count": v["n"],
                     **{label: _pct(v.get(key, 0.0)) for key, label in names.items()}} for k, v in safety.items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.expander("Most common mix-ups on field photos"):
            st.dataframe(pd.DataFrame(meta["test"]["field"]["top_confusions"]), hide_index=True, width="stretch")
    elif meta:
        st.markdown(f"In use: the original 12-class model (validation accuracy {_pct(meta.get('val_accuracy'))}).")
    if comparison and comparison.get("results"):
        st.markdown("**Networks compared** (same photos for all; " + comparison["method"].lower() + ")")
        st.dataframe(pd.DataFrame([{
            "Network": r["backbone"], "Lab (val)": _pct(r["val_lab"]["accuracy"]),
            "Field (val)": _pct(r["val_field"]["accuracy"]), "Lab (test)": _pct(r["test_lab"]["accuracy"]),
            "Field (test)": _pct(r["test_field"]["accuracy"]), "ms per photo": r["latency_ms"],
            "Size (MB)": r["size_mb"], "About": r["description"]} for r in comparison["results"]]),
            hide_index=True, width="stretch")
        if comparison.get("reason"):
            st.caption(f"Pick rule: {comparison['pick_rule']} Result: {comparison['reason']}.")


def _crop() -> None:
    st.subheader("🧪 Soil-test crop model")
    metrics, comparison = _read(CROP_METRICS_PATH), _read(CROP_COMPARISON_PATH)
    if metrics:
        st.markdown(f"In use: **{metrics.get('model', 'Random forest')}**, {len(metrics['crops'])} crops, "
                    f"test accuracy {_pct(metrics['test_accuracy'])}, cross-validation "
                    f"{_pct(metrics['cv_accuracy_mean'])} ± {_pct(metrics['cv_accuracy_std'])}.")
    if comparison:
        st.dataframe(pd.DataFrame([{
            "Model": r["model"], "Cross-validation": _pct(r["cv_accuracy_mean"]), "Test": _pct(r["test_accuracy"]),
            "Wrong on test": r["test_errors"], "Sure about random readings": _pct(r.get("unusual_confidence")),
            "ms per answer": r["predict_ms"], "Size (KB)": r["size_kb"]} for r in comparison["results"]]),
            hide_index=True, width="stretch")
        st.caption(f"Pick rule: {comparison['pick_rule']} Result: {comparison['reason']}.")


def render() -> None:
    st.caption("How the app's models were chosen and how well they do on photos and data they never saw in training.")
    _disease()
    _crop()
    st.subheader("📍 Field planner")
    st.markdown("Not a trained model: it applies the FAO **EcoCrop** database (temperature, rain and soil needs of "
                "65 crops) to 5 years of daily weather from **Open-Meteo**, soil from **ISRIC SoilGrids**, and FAO-56 "
                "crop water use for the watering plan. See docs/3_System_Design.txt for the method.")
