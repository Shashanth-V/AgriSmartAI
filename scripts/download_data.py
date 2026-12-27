"""Download the PlantVillage leaf image subset.

Usage: python scripts/download_data.py [--help]
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    runpy.run_module("agrismart.disease.data", run_name="__main__")
