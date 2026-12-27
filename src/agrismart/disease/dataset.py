"""Which image goes where: the train / validation / test split used for training and model comparison.

- PlantVillage: each class is split 70 / 15 / 15.
- PlantDoc: its own test folder is the field-photo test set; its train folder is split 85 / 15
  into train and validation. Field photos are repeated twice in training so the model pays
  them more attention (they are fewer, and closer to what farmers upload).
- Plant-check photos (not plants, other plants): split 70 / 15 / 15; they never train the
  disease classifier, only the "is this a plant?" check.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from agrismart.config import IMAGE_SIZE, PLANT_CHECK_DIR, PLANTDOC_DIR, PLANTVILLAGE_DIR, SEED

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
FIELD_REPEAT = 2


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def _split(paths: list[Path], fractions: tuple[float, ...], names: tuple[str, ...], rng: random.Random):
    paths = paths[:]
    rng.shuffle(paths)
    cuts = np.cumsum([round(f * len(paths)) for f in fractions[:-1]])
    parts = np.split(np.array(paths, dtype=object), cuts)
    return [(str(p), name) for part, name in zip(parts, names, strict=True) for p in part]


def class_names(pv_dir: Path = PLANTVILLAGE_DIR) -> list[str]:
    return sorted(d.name for d in pv_dir.iterdir() if d.is_dir() and _images(d))


def build_manifest(seed: int = SEED) -> tuple[list[str], pd.DataFrame]:
    """(class names, table with columns path, cls, label, split, source). label is -1 for plant-check images."""
    rng = random.Random(seed)
    classes = class_names()
    index = {c: i for i, c in enumerate(classes)}
    rows = []
    for cls in classes:
        for path, split in _split(_images(PLANTVILLAGE_DIR / cls), (0.70, 0.15, 0.15), ("train", "val", "test"), rng):
            rows.append((path, cls, index[cls], split, "plantvillage"))
    for cls in classes:
        for path, split in _split(_images(PLANTDOC_DIR / "train" / cls), (0.85, 0.15), ("train", "val"), rng):
            rows.append((path, cls, index[cls], split, "plantdoc"))
        rows += [(str(p), cls, index[cls], "test", "plantdoc") for p in _images(PLANTDOC_DIR / "test" / cls)]
    for kind in ("not_plant", "other_plant"):
        for folder in sorted((PLANT_CHECK_DIR / kind).glob("*")):
            for path, split in _split(_images(folder), (0.70, 0.15, 0.15), ("train", "val", "test"), rng):
                rows.append((path, folder.name, -1, split, kind))
    return classes, pd.DataFrame(rows, columns=["path", "cls", "label", "split", "source"])


def disease_rows(manifest: pd.DataFrame, split: str, repeat_field: bool = False) -> pd.DataFrame:
    rows = manifest[(manifest.label >= 0) & (manifest.split == split)]
    if repeat_field:
        rows = pd.concat([rows] + [rows[rows.source == "plantdoc"]] * (FIELD_REPEAT - 1), ignore_index=True)
    return rows


def field_weights(rows: pd.DataFrame) -> np.ndarray:
    """Sample weights that make field photos count as much, in total, as lab photos."""
    field = (rows.source == "plantdoc").to_numpy()
    n_field, n_lab = field.sum(), (~field).sum()
    if not n_field or not n_lab:
        return np.ones(len(rows), dtype="float32")
    return np.where(field, n_lab / n_field, 1.0).astype("float32")


def tf_dataset(paths, labels=None, weights=None, batch_size: int = 32, shuffle: bool = False, seed: int = SEED):
    """Decode, centre-crop to a square and resize to IMAGE_SIZE (as the app does), batch. Pixels stay 0..255."""
    import tensorflow as tf

    def load(path):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        h, w = tf.shape(img)[0], tf.shape(img)[1]
        side = tf.minimum(h, w)
        img = tf.image.crop_to_bounding_box(img, (h - side) // 2, (w - side) // 2, side, side)
        img = tf.cast(tf.image.resize(img, IMAGE_SIZE, antialias=True), tf.float32)
        img.set_shape(IMAGE_SIZE + (3,))
        return img

    parts = [tf.constant(list(paths))]
    if labels is not None:
        parts.append(tf.constant(list(labels)))
    if weights is not None:
        parts.append(tf.constant(list(weights), dtype=tf.float32))
    ds = tf.data.Dataset.from_tensor_slices(tuple(parts) if len(parts) > 1 else parts[0])
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map((lambda p: load(p)) if len(parts) == 1 else (lambda p, *rest: (load(p), *rest)),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
