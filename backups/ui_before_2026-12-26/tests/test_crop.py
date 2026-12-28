import math

import pytest

from agrismart.crop import CROP_FIELDS, CropRecommender, check_inputs
from agrismart.crop.schema import InvalidInput, validate

DEFAULTS = {k: f.default for k, f in CROP_FIELDS.items()}


@pytest.mark.parametrize("bad", ["abc", None, "", math.nan, math.inf, -1, 10_000])
def test_validate_rejects_bad_values(bad):
    with pytest.raises(InvalidInput):
        validate({**DEFAULTS, "N": bad})


def test_validate_accepts_numeric_strings():
    assert validate({**DEFAULTS, "ph": "6.5"})["ph"] == 6.5


def test_check_inputs_warns_outside_training_range_and_zero_npk():
    warnings = check_inputs({**DEFAULTS, "N": 0, "P": 0, "K": 0, "rainfall": 2500})
    assert any("outside what the model learned" in w for w in warnings)
    assert any("all 0" in w for w in warnings)


def test_check_inputs_quiet_for_normal_values():
    assert check_inputs(DEFAULTS) == []


@pytest.fixture(scope="module")
def recommender():
    return CropRecommender.load()


def test_recommends_rice_for_rice_conditions(recommender):
    suggestions = recommender.recommend(DEFAULTS)
    assert len(suggestions) == 3
    assert suggestions[0].crop == "rice"
    assert suggestions[0].confidence >= suggestions[1].confidence >= suggestions[2].confidence


def test_feature_importance_sums_to_one(recommender):
    importance = recommender.feature_importance()
    assert sum(importance.values()) == pytest.approx(1.0)
    assert set(importance) == {f.label for f in CROP_FIELDS.values()}


def test_recommend_validates(recommender):
    with pytest.raises(InvalidInput):
        recommender.recommend({**DEFAULTS, "humidity": 150})
