"""Is this photo of a plant at all? A small classifier on the disease model's own image features.

Trained on leaves (PlantVillage, PlantDoc) and flowers as "plant", and everyday photos
(Imagenette) plus generated screenshots, documents, charts and noise as "not a plant".
It answers before the disease model does, so a photo of a person or a page of text is
turned away with a clear message instead of getting a made-up diagnosis.

The weights live in models/plant_check.npz (built by agrismart.disease.train).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agrismart.config import IMAGE_SIZE, PLANT_CHECK_PATH, PLANT_MIN_PROBABILITY, SEED


@dataclass(frozen=True)
class PlantCheck:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float = PLANT_MIN_PROBABILITY

    def probability(self, features: np.ndarray) -> np.ndarray:
        """P(plant) for each row of image features."""
        z = ((np.atleast_2d(features) - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, path: Path = PLANT_CHECK_PATH) -> None:
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef,
                 intercept=np.array([self.intercept]), threshold=np.array([self.threshold]))

    @classmethod
    def load(cls, path: Path = PLANT_CHECK_PATH) -> PlantCheck | None:
        if not Path(path).exists():
            return None
        d = np.load(path)
        return cls(d["mean"], d["scale"], d["coef"], float(d["intercept"][0]), float(d["threshold"][0]))

    @classmethod
    def fit(cls, features: np.ndarray, is_plant: np.ndarray) -> PlantCheck:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(features)
        lr = LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced")
        lr.fit(scaler.transform(features), is_plant.astype(int))
        return cls(scaler.mean_.astype("float32"), np.maximum(scaler.scale_, 1e-6).astype("float32"),
                   lr.coef_[0].astype("float32"), float(lr.intercept_[0]))


def synthetic_non_plants(n: int, seed: int = SEED) -> np.ndarray:
    """Screenshots, text pages, charts, noise and flat shapes: the non-photos people upload by mistake."""
    rng = np.random.default_rng(seed)
    w, h = IMAGE_SIZE
    images = []
    for i in range(n):
        kind = i % 6
        bg = tuple(int(v) for v in rng.integers(180 if kind != 5 else 0, 256, 3))
        img = Image.new("RGB", (w * 2, h * 2), bg)
        draw = ImageDraw.Draw(img)
        ink = tuple(int(v) for v in rng.integers(0, 90, 3))
        if kind == 0:    # table / spreadsheet screenshot
            rows, cols = int(rng.integers(5, 16)), int(rng.integers(2, 6))
            for r in range(rows):
                y = 10 + r * (2 * h - 20) // rows
                draw.line([(5, y), (2 * w - 5, y)], fill=(170, 170, 170))
                for c in range(cols):
                    cell = f"{rng.integers(0, 999)}.{rng.integers(0, 99)}"
                    draw.text((10 + c * (2 * w) // cols, y + 4), cell, fill=ink)
        elif kind == 1:  # page of text
            for line in range(int(rng.integers(8, 25))):
                y = 12 + line * 17
                words = " ".join("x" * int(rng.integers(2, 9)) for _ in range(int(rng.integers(3, 9))))
                draw.text((12, y), words, fill=ink)
        elif kind == 2:  # bar chart
            bars = int(rng.integers(3, 10))
            for b in range(bars):
                top = int(rng.integers(30, 2 * h - 30))
                color = tuple(int(v) for v in rng.integers(0, 256, 3))
                left, right = 20 + b * (2 * w - 40) // bars, 10 + (b + 1) * (2 * w - 40) // bars
                draw.rectangle([left, top, right, 2 * h - 20], fill=color)
        elif kind == 3:  # app screen with buttons
            for _ in range(int(rng.integers(3, 8))):
                x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h * 2 - 40))
                color = tuple(int(v) for v in rng.integers(0, 256, 3))
                draw.rounded_rectangle([x0, y0, x0 + int(rng.integers(60, w)), y0 + 36], 8, fill=color)
                draw.text((x0 + 8, y0 + 12), "Button", fill=(255, 255, 255))
        elif kind == 4:  # random noise
            img = Image.fromarray(rng.integers(0, 256, (h * 2, w * 2, 3), dtype=np.uint8))
        else:            # flat colour with shapes
            for _ in range(int(rng.integers(2, 7))):
                box = sorted(rng.integers(0, 2 * w, 2)) + sorted(rng.integers(0, 2 * h, 2))
                color = tuple(int(v) for v in rng.integers(0, 256, 3))
                draw.ellipse([box[0], box[2], box[1] + 1, box[3] + 1], fill=color)
        images.append(np.asarray(img.resize(IMAGE_SIZE), dtype="float32"))
    return np.stack(images)
