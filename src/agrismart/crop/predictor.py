"""Load the trained crop pipeline and turn readings into ranked crop suggestions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from agrismart.config import CROP_MODEL_PATH, CROP_TOP_K
from agrismart.crop.schema import CROP_FIELDS, validate


@dataclass(frozen=True)
class CropSuggestion:
    crop: str
    confidence: float


class ModelUnavailable(RuntimeError):
    """The model file is missing or cannot be loaded. The message is safe to show users."""


class CropRecommender:
    def __init__(self, pipeline, encoder, features: list[str], importance: dict[str, float] | None = None,
                 model_name: str = ""):
        self.pipeline = pipeline
        self.encoder = encoder
        self.features = features
        self.importance = importance
        self.model_name = model_name

    @classmethod
    def load(cls, path: Path = CROP_MODEL_PATH) -> CropRecommender:
        if not path.exists():
            raise ModelUnavailable("The crop model file is missing (models/crop_model.joblib). "
                                   "Run the start script again to rebuild it.")
        try:
            bundle = joblib.load(path)
            return cls(bundle["pipeline"], bundle["encoder"], bundle["features"], bundle.get("importance"),
                       bundle.get("model_name", ""))
        except Exception as e:
            raise ModelUnavailable("The crop model file couldn't be loaded. It may be damaged, or the installed "
                                   "packages don't match requirements.txt. Delete the .venv folder and run the "
                                   "start script again.") from e

    def recommend(self, values: dict, top_k: int = CROP_TOP_K) -> list[CropSuggestion]:
        clean = validate(values)
        X = pd.DataFrame([clean])[self.features]
        probs = self.pipeline.predict_proba(X)[0]
        order = np.argsort(probs)[::-1][:top_k]
        return [CropSuggestion(str(self.encoder.classes_[i]), float(probs[i])) for i in order]

    def feature_importance(self) -> dict[str, float]:
        """Feature label -> share of the model's accuracy that depends on it (sums to 1)."""
        if self.importance:
            values = [self.importance.get(f, 0.0) for f in self.features]
        else:  # models saved before importance was stored: tree models carry their own
            values = list(self.pipeline.named_steps["model"].feature_importances_)
        total = sum(values) or 1.0
        return {CROP_FIELDS[f].label: float(v / total) for f, v in zip(self.features, values, strict=True)}
