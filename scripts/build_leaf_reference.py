"""Rebuild models/leaf_reference.npy (the not-a-leaf check) from the current disease model.

Run this after replacing models/disease_model.keras without using scripts/train_disease.py.
Usage: python scripts/build_leaf_reference.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agrismart.config import DISEASE_MODEL_PATH  # noqa: E402
from agrismart.disease.leaf_check import build_reference  # noqa: E402

if __name__ == "__main__":
    import tensorflow as tf

    build_reference(tf.keras.models.load_model(DISEASE_MODEL_PATH))
