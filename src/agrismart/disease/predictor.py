"""Load the disease model and diagnose leaf photos, with the plant check and not-a-leaf guard built in.

Order of checks for every photo:
1. Is it a plant at all? (plant_check; skipped for older models without models/plant_check.npz)
2. Is it like the leaves the model learned from? (leaf_check similarity)
3. Which plant, and which disease, and how sure is the model?
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from agrismart.config import (
    DISEASE_CLASSES_PATH,
    DISEASE_MODEL_PATH,
    DISEASE_TOP_K,
    LEAF_REFERENCE_PATH,
    PLANT_CHECK_PATH,
)
from agrismart.disease import leaf_check
from agrismart.disease.images import to_model_input
from agrismart.disease.leaf_check import Verdict
from agrismart.disease.plant_check import PlantCheck
from agrismart.utils.text import pretty_label


class ModelUnavailable(RuntimeError):
    """The model files are missing or cannot be loaded. The message is safe to show users."""


def plant_of(label: str) -> str:
    return pretty_label(label.split("___")[0])


def condition_of(label: str) -> str:
    """'Tomato___Late_blight' -> 'Late blight'; healthy classes -> 'Healthy'."""
    part = label.split("___")[-1]
    return "Healthy" if part.lower() == "healthy" else pretty_label(part)


@dataclass(frozen=True)
class Diagnosis:
    verdict: Verdict
    label: str                      # raw class name, e.g. "Tomato___Late_blight"
    confidence: float
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    similarity: float | None = None
    plant_probability: float | None = None   # P(photo shows a plant), None without a plant check
    plant: str = ""                          # most likely plant, e.g. "Tomato"
    plant_confidence: float = 0.0            # sum of the probabilities of that plant's classes
    supported_plants: tuple[str, ...] = ()

    @property
    def message(self) -> str:
        return leaf_check.MESSAGES[self.verdict].format(plants=", ".join(self.supported_plants))

    @property
    def display_label(self) -> str:
        return pretty_label(self.label)

    @property
    def condition(self) -> str:
        return condition_of(self.label)

    @property
    def is_healthy(self) -> bool:
        return self.label.lower().endswith("healthy")


class DiseaseDetector:
    def __init__(self, model, classes: list[str], reference: np.ndarray | None,
                 plant_check: PlantCheck | None = None, thresholds: dict | None = None, info: dict | None = None):
        import tensorflow as tf

        self.model = model
        self.classes = classes
        self.reference = reference
        self.plant_check = plant_check
        self.thresholds = thresholds or {}
        self.info = info or {}
        self.embedder = leaf_check.make_embedder(model)
        # One pass gives both the class probabilities and the features the checks need.
        self._both = tf.keras.Model(model.inputs, [model.output, self.embedder.output])

    @classmethod
    def load(cls, model_path: Path = DISEASE_MODEL_PATH, classes_path: Path = DISEASE_CLASSES_PATH,
             reference_path: Path = LEAF_REFERENCE_PATH, plant_check_path: Path = PLANT_CHECK_PATH) -> DiseaseDetector:
        if not (model_path.exists() and classes_path.exists()):
            raise ModelUnavailable("The disease model files are missing from the models folder. "
                                   "Run the start script again to rebuild them.")
        try:
            import tensorflow as tf
        except ImportError as e:
            raise ModelUnavailable("TensorFlow isn't installed. "
                                   "Delete the .venv folder and run the start script again.") from e
        try:
            model = tf.keras.models.load_model(model_path)
            info = json.loads(classes_path.read_text())
            classes = info["classes"]
        except Exception as e:
            raise ModelUnavailable("The disease model couldn't be loaded. It may be damaged. "
                                   "Run the start script again to rebuild it.") from e
        reference = leaf_check.load_reference(reference_path)
        if reference is not None and reference.shape[1] != leaf_check.make_embedder(model).output.shape[-1]:
            reference = None   # left over from a different model; better no check than a wrong one
        plant_check = PlantCheck.load(plant_check_path)
        if plant_check is not None and plant_check.coef.shape[0] != leaf_check.make_embedder(model).output.shape[-1]:
            plant_check = None
        return cls(model, classes, reference, plant_check, info.get("thresholds"), info)

    @property
    def has_leaf_check(self) -> bool:
        return self.reference is not None

    @property
    def has_plant_check(self) -> bool:
        return self.plant_check is not None

    @property
    def supported_plants(self) -> list[str]:
        return sorted({plant_of(c) for c in self.classes})

    def diseases_by_plant(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for c in self.classes:
            out.setdefault(plant_of(c), []).append(condition_of(c))
        return out

    def diagnose(self, img: Image.Image, top_k: int = DISEASE_TOP_K) -> Diagnosis:
        batch = to_model_input(img)
        probs, feats = self._both.predict(batch, verbose=0)
        probs = probs[0]
        order = np.argsort(probs)[::-1][:top_k]
        best, conf = self.classes[order[0]], float(probs[order[0]])

        by_plant: dict[str, float] = {}
        for c, p in zip(self.classes, probs, strict=True):
            by_plant[plant_of(c)] = by_plant.get(plant_of(c), 0.0) + float(p)
        plant, plant_conf = max(by_plant.items(), key=lambda kv: kv[1])

        sim = float(leaf_check.similarities(feats, self.reference)[0]) if self.has_leaf_check else None
        p_plant = float(self.plant_check.probability(feats)[0]) if self.has_plant_check else None
        if p_plant is not None and p_plant < self.plant_check.threshold:
            verdict = Verdict.NOT_PLANT
        else:
            verdict = leaf_check.assess(sim, conf, self.thresholds)
        return Diagnosis(
            verdict=verdict, label=best, confidence=conf,
            alternatives=[(self.classes[i], float(probs[i])) for i in order[1:]],
            similarity=sim, plant_probability=p_plant, plant=plant, plant_confidence=plant_conf,
            supported_plants=tuple(self.supported_plants),
        )
