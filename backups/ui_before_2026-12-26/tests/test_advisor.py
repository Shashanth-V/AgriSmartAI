from agrismart.advisor import Advisor
from agrismart.advisor.prompts import crop_prompt, disease_prompt
from agrismart.config import Settings


class Fake:
    def __init__(self, name, answer=None, error=None):
        self.name, self.answer, self.error, self.calls = name, answer, error, 0

    def ask(self, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return self.answer


CROPS = [("rice", 0.9), ("jute", 0.1)]
INPUTS = {"N": 90, "P": 42, "K": 43, "ph": 6.5}


def test_falls_through_failing_and_empty_providers():
    broken, empty, good = Fake("A", error=TimeoutError("down")), Fake("B", answer="  "), Fake("C", answer="Plant rice.")
    advice = Advisor(Settings(), [broken, empty, good]).crop(CROPS, INPUTS)
    assert (advice.text, advice.source) == ("Plant rice.", "C")
    assert broken.calls == empty.calls == 1


def test_template_when_everything_fails():
    advice = Advisor(Settings(), [Fake("A", error=RuntimeError("401 bad key"))]).disease("Tomato___Late_blight", 0.9)
    assert advice.source == "Template"
    assert "Tomato - Late blight" in advice.text


def test_template_when_nothing_configured():
    advisor = Advisor(Settings())
    assert advisor.providers == []
    advice = advisor.crop(CROPS, {"N": 10, "P": 10, "K": 10, "ph": 5.0})
    assert advice.source == "Template"
    assert "acidic" in advice.text and "Nitrogen is low" in advice.text


def test_healthy_template():
    assert "healthy" in Advisor(Settings()).disease("Apple___healthy", 0.97).text.lower()


def test_disease_template_is_specific():
    text = Advisor(Settings()).disease("Tomato___Tomato_Yellow_Leaf_Curl_Virus", 0.9).text
    assert "whitefl" in text and "label" in text


def test_every_disease_class_has_facts():
    from agrismart.disease.dataset import class_names
    from agrismart.disease.knowledge import DISEASES
    diseases = [c for c in class_names() if not c.endswith("healthy")]
    assert diseases and all(c in DISEASES for c in diseases)


FIELD = {"place": "Mandya", "soil": {"ph": 5.0, "fertility": "low"}, "can_irrigate": True,
         "top_crops": [{"crop": "Finger millet (Ragi)", "score": 0.95, "season_days": 100, "season_rain_mm": 120,
                        "watering_needed_mm": 150, "good": ["good temperatures (about 23°C)"], "problems": []},
                       {"crop": "Chickpea (Chana)", "score": 0.9, "season_days": 90, "season_rain_mm": 100,
                        "watering_needed_mm": 120, "good": [], "problems": []}]}


def test_field_template():
    advice = Advisor(Settings()).field(FIELD)
    assert advice.source == "Template"
    assert "Finger millet" in advice.text and "lime" in advice.text and "compost" in advice.text
    assert "Soil Health Card" in advice.text
    dry = Advisor(Settings()).field({"top_crops": [], "good_with_watering": [{"crop": "Chickpea (Chana)"}],
                                     "best_month_on_rain_alone": {"month": "June", "crops": ["Sorghum (Jowar)"]}})
    assert "rain alone" in dry.text and "Chickpea" in dry.text and "June" in dry.text


def test_field_prompt_carries_the_facts():
    from agrismart.advisor.prompts import field_prompt
    prompt = field_prompt(FIELD)
    assert "Finger millet (Ragi)" in prompt and "Only use the crops listed" in prompt


def test_prompts_include_the_facts():
    assert "rice (90%)" in crop_prompt(CROPS, INPUTS) and "ph=6.5" in crop_prompt(CROPS, INPUTS)
    assert "Tomato___Late_blight" in disease_prompt("Tomato___Late_blight", 0.8)
