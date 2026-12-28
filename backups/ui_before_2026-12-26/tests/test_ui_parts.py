"""Render the disease result for every verdict without a model or an upload (AppTest can't upload files)."""
import pytest
from streamlit.testing.v1 import AppTest


def _render(verdict: str, label: str, has_plant_check: bool = True):
    import sys

    from agrismart.config import PROJECT_ROOT

    sys.path.insert(0, str(PROJECT_ROOT / "app"))
    from agrismart.disease.leaf_check import Verdict
    from agrismart.disease.predictor import Diagnosis
    from components import disease_page

    result = Diagnosis(Verdict(verdict), label, 0.83, [("Tomato___Early_blight", 0.1), ("Tomato___healthy", 0.05)],
                       similarity=0.7, plant_probability=0.97, plant="Tomato", plant_confidence=0.95,
                       supported_plants=("Potato", "Tomato"))
    if disease_page._steps(result, has_plant_check):
        disease_page._about(result)


@pytest.mark.parametrize("verdict,label", [
    ("ok", "Tomato___Late_blight"), ("ok", "Tomato___healthy"), ("ok", "Tomato___Tomato_mosaic_virus"),
    ("unsure", "Tomato___Late_blight"), ("not_supported", "Tomato___Late_blight"), ("not_plant", "Tomato___healthy"),
])
def test_disease_result_renders(verdict, label):
    at = AppTest.from_function(_render, args=(verdict, label)).run()
    assert not at.exception
    text = " ".join(str(e.value) for e in [*at.markdown, *at.error, *at.warning, *at.success])
    if verdict == "not_plant":
        assert "doesn't look like a photo of a plant" in text and not at.metric
    elif verdict == "not_supported":
        assert "Potato, Tomato" in text and not at.metric
    else:
        assert "plant: Tomato" in text and at.metric[0].value in {"Late blight", "Healthy", "Tomato mosaic virus"}
    if verdict == "ok" and "mosaic" in label:
        assert any("Act today" in str(e.value) for e in at.error)
