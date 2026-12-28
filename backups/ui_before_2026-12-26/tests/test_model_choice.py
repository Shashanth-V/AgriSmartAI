"""The rules that pick the disease network and the crop model, and the plant check's maths."""
import numpy as np

from agrismart.crop import compare as crop_compare
from agrismart.disease import compare as disease_compare
from agrismart.disease.plant_check import PlantCheck, synthetic_non_plants


def net(name, lab, field, ms):
    return {"backbone": name, "val_lab": {"accuracy": lab}, "val_field": {"accuracy": field},
            "val_score": (lab + field) / 2, "latency_ms": ms}


def test_disease_pick_skips_slow_networks_and_breaks_ties_by_speed():
    results = [net("Small", 0.92, 0.50, 30), net("Mid", 0.96, 0.56, 75), net("MidB", 0.96, 0.555, 80),
               net("Huge", 0.97, 0.60, 180)]
    winner, reason = disease_compare.choose(results)
    assert winner == "Mid"
    assert "Huge scored higher" in reason and "--backbone Huge" in reason


def test_disease_pick_prefers_faster_within_tolerance():
    winner, _ = disease_compare.choose([net("A", 0.950, 0.560, 60), net("B", 0.955, 0.562, 30)])
    assert winner == "B"


def crop(name, cv, ms, unusual):
    return {"model": name, "cv_accuracy_mean": cv, "predict_ms": ms, "unusual_confidence": unusual}


def test_crop_pick_rejects_overconfident_models():
    winner, reason = crop_compare.choose([crop("NB", 0.995, 0.5, 0.98), crop("RF", 0.993, 30, 0.35),
                                          crop("SVM", 0.979, 0.3, 0.26)])
    assert winner == "RF" and "NB" in reason


def test_crop_pick_takes_much_faster_model_within_tolerance():
    winner, _ = crop_compare.choose([crop("RF", 0.993, 30, 0.35), crop("ET", 0.992, 10, 0.3)])
    assert winner == "ET"


def test_unusual_readings_cover_the_training_ranges():
    _, X_train, *_ = crop_compare.load_split()
    odd = crop_compare.unusual_readings(X_train, 200)
    assert list(odd.columns) == list(X_train.columns) and len(odd) == 200
    assert (odd.min() >= X_train.min() - 1e-9).all() and (odd.max() <= X_train.max() + 1e-9).all()


def test_plant_check_fit_predict_save_load(tmp_path):
    rng = np.random.default_rng(0)
    plants, others = rng.normal(1, 0.5, (200, 16)), rng.normal(-1, 0.5, (200, 16))
    check = PlantCheck.fit(np.vstack([plants, others]), np.r_[np.ones(200, bool), np.zeros(200, bool)])
    assert check.probability(plants).mean() > 0.9 and check.probability(others).mean() < 0.1
    check.save(tmp_path / "pc.npz")
    loaded = PlantCheck.load(tmp_path / "pc.npz")
    assert np.allclose(loaded.probability(plants[:5]), check.probability(plants[:5]))
    assert PlantCheck.load(tmp_path / "missing.npz") is None


def test_synthetic_non_plants():
    images = synthetic_non_plants(12)
    assert images.shape == (12, 224, 224, 3) and images.max() <= 255 and images.min() >= 0
    assert len({float(img.std()) for img in images}) > 6   # varied, not all the same picture
