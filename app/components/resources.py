"""Cached, process-wide resources (models, advisor) and cached advice calls."""
from __future__ import annotations

import json

import streamlit as st

from agrismart.advisor import Advice, Advisor
from agrismart.crop import CropRecommender
from agrismart.crop.predictor import ModelUnavailable as CropModelUnavailable
from agrismart.crop.schema import training_ranges
from agrismart.disease import DiseaseDetector
from agrismart.disease.predictor import ModelUnavailable as DiseaseModelUnavailable


@st.cache_resource(show_spinner="Loading crop model...")
def crop_recommender() -> tuple[CropRecommender | None, str | None]:
    try:
        return CropRecommender.load(), None
    except CropModelUnavailable as e:
        return None, str(e)


@st.cache_resource(show_spinner="Loading disease model (the first time can take a minute)...")
def disease_detector() -> tuple[DiseaseDetector | None, str | None]:
    try:
        return DiseaseDetector.load(), None
    except DiseaseModelUnavailable as e:
        return None, str(e)


@st.cache_data
def crop_training_ranges() -> dict[str, tuple[float, float]]:
    return training_ranges()


@st.cache_resource
def advisor() -> Advisor:
    return Advisor()


@st.cache_data(ttl=3600, show_spinner=False)
def crop_advice(crops: tuple[tuple[str, float], ...], inputs: tuple[tuple[str, float], ...]) -> Advice:
    return advisor().crop(list(crops), dict(inputs))


@st.cache_data(ttl=3600, show_spinner=False)
def disease_advice(disease: str, confidence: float) -> Advice:
    return advisor().disease(disease, confidence)


@st.cache_data(ttl=3600, show_spinner=False)
def _field_advice(summary_json: str) -> Advice:
    return advisor().field(json.loads(summary_json))


def field_advice(summary: dict) -> Advice:
    return _field_advice(json.dumps(summary, sort_keys=True, default=str))
