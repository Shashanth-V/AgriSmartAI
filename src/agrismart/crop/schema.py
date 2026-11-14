"""Input definitions and sanity checks for the crop model."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from agrismart.config import CROP_CSV, CROP_FEATURES


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    unit: str
    min: float      # hard limits: the UI refuses anything outside these
    max: float
    default: float
    step: float


CROP_FIELDS: dict[str, Field] = {f.key: f for f in [
    Field("N", "Nitrogen (N)", "kg/ha", 0, 300, 90, 1),
    Field("P", "Phosphorus (P)", "kg/ha", 0, 300, 42, 1),
    Field("K", "Potassium (K)", "kg/ha", 0, 400, 43, 1),
    Field("temperature", "Temperature", "°C", -10, 60, 21, 0.5),
    Field("humidity", "Humidity", "%", 0, 100, 82, 0.5),
    Field("ph", "Soil pH", "0-14", 0, 14, 6.5, 0.1),
    Field("rainfall", "Rainfall", "mm", 0, 5000, 203, 1),
]}
assert list(CROP_FIELDS) == CROP_FEATURES

# Ranges seen in the training data, used if the CSV is not available.
FALLBACK_TRAINING_RANGES = {
    "N": (0, 140), "P": (5, 145), "K": (5, 205), "temperature": (8.8, 43.7),
    "humidity": (14.3, 100), "ph": (3.5, 9.9), "rainfall": (20.2, 298.6),
}


def training_ranges() -> dict[str, tuple[float, float]]:
    try:
        df = pd.read_csv(CROP_CSV, usecols=CROP_FEATURES)
        return {f: (float(df[f].min()), float(df[f].max())) for f in CROP_FEATURES}
    except Exception:
        return FALLBACK_TRAINING_RANGES


class InvalidInput(ValueError):
    """Raised when a value is missing, not a number, or outside the hard limits."""


def validate(values: dict) -> dict[str, float]:
    """Return clean float values, or raise InvalidInput with a plain-language message."""
    clean = {}
    for key, field in CROP_FIELDS.items():
        raw = values.get(key)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise InvalidInput(f"{field.label} must be a number.") from None
        if value != value or value in (float("inf"), float("-inf")):
            raise InvalidInput(f"{field.label} must be a real number.")
        if not field.min <= value <= field.max:
            raise InvalidInput(f"{field.label} must be between {field.min:g} and {field.max:g} {field.unit}.")
        clean[key] = value
    return clean


def check_inputs(values: dict[str, float], ranges: dict[str, tuple[float, float]] | None = None) -> list[str]:
    """Plain-language warnings for values that are allowed but suspicious."""
    ranges = ranges or training_ranges()
    warnings = []
    outside = [
        f"{CROP_FIELDS[k].label} ({values[k]:g}; learned range {lo:g}-{hi:g})"
        for k, (lo, hi) in ranges.items() if not lo <= values[k] <= hi
    ]
    if outside:
        warnings.append("These values are outside what the model learned from, so the recommendation will be "
                        "less reliable: " + "; ".join(outside) + ". Double-check them.")
    if values["N"] == 0 and values["P"] == 0 and values["K"] == 0:
        warnings.append("Nitrogen, phosphorus and potassium are all 0. That is very unusual. "
                        "Check your soil test values.")
    return warnings
