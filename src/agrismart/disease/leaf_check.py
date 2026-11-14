"""Out-of-distribution check: is this photo like the leaves the model learned from?

A classifier always answers with one of its classes, even for a screenshot. So we
compare the photo with the training photos in the model's own feature space (the
numbers the network produces just before the output layer):

    similarity = mean cosine similarity to the 5 most similar training photos

The training-photo features are saved in models/leaf_reference.npy. The thresholds are
calibrated on validation photos when the model is trained and stored in
models/disease_classes.json; the LEAF_* values in agrismart.config are the fallback.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np

from agrismart.config import (
    LEAF_MIN_CONFIDENCE,
    LEAF_NEIGHBOURS,
    LEAF_REFERENCE_PATH,
    LEAF_REJECT_BELOW,
    LEAF_UNSURE_BELOW,
    SEED,
)
from agrismart.logging_setup import get_logger

log = get_logger(__name__)
REFERENCE_PER_CLASS = 150


class Verdict(str, Enum):
    OK = "ok"
    UNSURE = "unsure"                 # looks like a supported leaf, but the answer is a guess
    NOT_SUPPORTED = "not_supported"   # a plant (or plant-like), but not a leaf the model knows
    NOT_PLANT = "not_plant"           # not a plant at all


MESSAGES = {
    Verdict.NOT_PLANT: "This doesn't look like a photo of a plant. Upload a clear, close-up photo of one leaf.",
    Verdict.NOT_SUPPORTED: ("This doesn't look like a leaf of a plant the app can check. It knows: {plants}. "
                            "Take a close-up of a single leaf that fills most of the photo."),
    Verdict.UNSURE: ("The model isn't sure about this photo. It may not be one of the plants it knows ({plants}), "
                     "or the photo may be blurry, dark or show more than one leaf. Treat the result below as a "
                     "guess and try a sharper close-up of one leaf."),
    Verdict.OK: "",
}

DEFAULT_THRESHOLDS = {"leaf_reject_below": LEAF_REJECT_BELOW, "leaf_unsure_below": LEAF_UNSURE_BELOW,
                      "min_confidence": LEAF_MIN_CONFIDENCE}


def make_embedder(model):
    """Same network, cut at the pooling layer: outputs image features instead of class probabilities."""
    import tensorflow as tf

    pool = next(layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D))
    return tf.keras.Model(model.inputs, pool.output)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def reference_indices(manifest, classes: list[str], per_class: int = REFERENCE_PER_CLASS) -> list[int]:
    """Training leaves used as the reference: up to per_class lab photos per class, plus all field photos."""
    rng = np.random.default_rng(SEED)
    train = manifest.split == "train"
    idx: list[int] = []
    for cls in classes:
        pool = np.flatnonzero((train & (manifest.cls == cls) & (manifest.source == "plantvillage")).to_numpy())
        idx += [int(i) for i in rng.choice(pool, min(per_class, len(pool)), replace=False)]
    idx += [int(i) for i in np.flatnonzero((train & (manifest.source == "plantdoc")).to_numpy())]
    return idx


def build_reference(model, out_path: Path = LEAF_REFERENCE_PATH) -> np.ndarray:
    from agrismart.disease.dataset import build_manifest, tf_dataset

    classes, manifest = build_manifest()
    rows = manifest.iloc[reference_indices(manifest, classes)]
    feats = make_embedder(model).predict(tf_dataset(rows.path, batch_size=64), verbose=0)
    ref = normalize(feats).astype("float16")
    np.save(out_path, ref)
    log.info("Saved leaf reference (%d images) to %s", len(ref), out_path)
    return ref


def load_reference(path: Path = LEAF_REFERENCE_PATH) -> np.ndarray | None:
    return np.load(path).astype("float32") if Path(path).exists() else None


def similarities(features: np.ndarray, reference: np.ndarray, batch: int = 512) -> np.ndarray:
    """For each row of features: mean cosine similarity to its LEAF_NEIGHBOURS nearest reference photos."""
    emb = normalize(np.atleast_2d(features).astype("float32"))
    out = []
    for i in range(0, len(emb), batch):
        sims = emb[i:i + batch] @ reference.T
        out.append(np.sort(sims, axis=1)[:, -LEAF_NEIGHBOURS:].mean(axis=1))
    return np.concatenate(out)


def assess(sim: float | None, confidence: float, thresholds: dict | None = None) -> Verdict:
    """Verdict for a photo that passed the plant check (or when there is no plant check)."""
    t = DEFAULT_THRESHOLDS | (thresholds or {})
    if sim is not None and sim < t["leaf_reject_below"]:
        return Verdict.NOT_SUPPORTED
    if (sim is not None and sim < t["leaf_unsure_below"]) or confidence < t["min_confidence"]:
        return Verdict.UNSURE
    return Verdict.OK
