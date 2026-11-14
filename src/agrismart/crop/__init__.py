"""Crop recommendation: which crop suits a field's soil and climate."""
from agrismart.crop.predictor import CropRecommender, CropSuggestion
from agrismart.crop.schema import CROP_FIELDS, check_inputs

__all__ = ["CropRecommender", "CropSuggestion", "CROP_FIELDS", "check_inputs"]
