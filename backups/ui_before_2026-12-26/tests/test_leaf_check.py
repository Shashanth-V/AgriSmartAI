import numpy as np

from agrismart.disease.leaf_check import MESSAGES, Verdict, assess, normalize, similarities


def test_assess_thresholds():
    assert assess(0.40, 0.99) is Verdict.NOT_SUPPORTED   # confident model, but photo unlike any training leaf
    assert assess(0.61, 0.95) is Verdict.UNSURE
    assert assess(0.80, 0.30) is Verdict.UNSURE          # looks like a leaf, but no clear answer
    assert assess(0.80, 0.90) is Verdict.OK
    assert assess(None, 0.90) is Verdict.OK              # reference file missing: fall back to confidence only


def test_assess_uses_calibrated_thresholds():
    t = {"leaf_reject_below": 0.3, "leaf_unsure_below": 0.4, "min_confidence": 0.6}
    assert assess(0.35, 0.99, t) is Verdict.UNSURE
    assert assess(0.45, 0.55, t) is Verdict.UNSURE
    assert assess(0.45, 0.65, t) is Verdict.OK


def test_similarities_per_photo():
    reference = normalize(np.eye(4)[:3])
    sims = similarities(np.array([[1.0, 0, 0, 0], [0, 0, 0, 1.0]]), reference)
    assert sims.shape == (2,) and sims[0] > sims[1]


def test_messages_name_the_plants():
    assert "{plants}" in MESSAGES[Verdict.NOT_SUPPORTED] and "{plants}" in MESSAGES[Verdict.UNSURE]
