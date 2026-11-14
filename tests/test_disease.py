"""End-to-end disease detection, including the plant check and not-a-leaf guard. Loads TensorFlow, so marked slow."""
import pytest
from PIL import Image

from agrismart.disease import DiseaseDetector
from agrismart.disease.leaf_check import Verdict
from agrismart.disease.plant_check import synthetic_non_plants

pytestmark = pytest.mark.slow
REJECTED = (Verdict.NOT_PLANT, Verdict.NOT_SUPPORTED)


@pytest.fixture(scope="module")
def detector():
    return DiseaseDetector.load()


def test_leaf_is_diagnosed(detector, leaf_image):
    result = detector.diagnose(leaf_image)
    assert result.verdict is Verdict.OK
    assert result.label == "Tomato___Late_blight"
    assert result.plant == "Tomato" and result.plant_confidence >= result.confidence
    assert result.condition == "Late blight" and not result.is_healthy
    assert len(result.alternatives) == 2


@pytest.mark.parametrize("make", [
    lambda shot: shot,                                            # screenshot of a table
    lambda shot: Image.effect_noise((400, 400), 80).convert("RGB"),  # random noise
])
def test_non_leaf_is_rejected(detector, table_screenshot, make):
    result = detector.diagnose(make(table_screenshot))
    assert result.verdict in REJECTED
    if detector.has_plant_check:
        assert result.verdict is Verdict.NOT_PLANT and result.plant_probability < 0.5


def test_generated_non_plants_are_rejected(detector):
    images = [Image.fromarray(a.astype("uint8")) for a in synthetic_non_plants(12, seed=7)]
    rejected = sum(detector.diagnose(img).verdict in REJECTED for img in images)
    assert rejected >= 11


def test_supported_plants(detector):
    assert {"Apple", "Corn (maize)", "Potato", "Tomato"} <= set(detector.supported_plants)
    assert sum(len(v) for v in detector.diseases_by_plant().values()) == len(detector.classes)


def test_messages_list_the_plants(detector, table_screenshot):
    result = detector.diagnose(table_screenshot)
    assert "{plants}" not in result.message
