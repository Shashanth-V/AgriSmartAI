"""Train the crop recommendation model.

Usage: python scripts/train_crop.py [--help]
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    runpy.run_module("agrismart.crop.train", run_name="__main__")
