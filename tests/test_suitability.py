"""EcoCrop crop scores on synthetic climates, so the expected answers are clear-cut."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from agrismart.field.soil import Soil
from agrismart.field.suitability import (
    Climate,
    best_planting_month,
    describe_score,
    effective_rain,
    irrigation_need,
    kc_curve,
    load_crops,
    months_label,
    ph_factor,
    ramp,
    rank_crops,
    score_crop,
)

TODAY = date(2026, 6, 1)


@pytest.fixture(scope="module")
def crops():
    return {c.key: c for c in load_crops()}


def test_crop_table_is_complete(crops):
    assert len(crops) == 65
    for c in crops.values():
        assert c.tmin <= c.topmn <= c.topmx <= c.tmax, c.key
        assert c.rmin <= c.ropmn <= c.ropmx <= c.rmax, c.key
        assert c.phmin <= c.phopmn <= c.phopmx <= c.phmax, c.key
        assert 0 < c.gmin <= c.gmax <= 365, c.key


def test_ramp():
    assert list(ramp([0, 5, 10, 20, 30, 35, 40], 0, 10, 30, 40)) == [0, 0.5, 1, 1, 1, 0.5, 0]


def test_ph_factor_is_a_soft_adjustment(crops):
    rice = crops["rice"]
    assert ph_factor(rice, None) == 1.0
    assert ph_factor(rice, 6.0) == 1.0
    assert 0.7 <= ph_factor(rice, 8.0) < 1.0
    assert ph_factor(rice, 9.5) == 0.3


def test_water_helpers(crops):
    assert effective_rain([0, 2, 10]).tolist() == [0.0, 0.0, 6.0]
    assert irrigation_need(np.full(20, 5.0), np.zeros(20)) == 100.0
    assert irrigation_need(np.full(20, 5.0), np.full(20, 20.0)) == 0.0
    curve = kc_curve(crops["maize"], 100)
    assert curve[0] == crops["maize"].kc_ini and curve.max() == pytest.approx(crops["maize"].kc_mid)


def test_monsoon_tropics_favour_rice(history_factory, crops):
    climate = Climate(history_factory(mean_c=27, swing_c=2, rain_mm_per_year=2500))
    rice = score_crop(crops["rice"], climate, TODAY, None, irrigated=False)
    wheat = score_crop(crops["wheat"], climate, TODAY, None, irrigated=False)
    assert rice.score > 0.8 and rice.years == 5
    assert wheat.score < 0.2 and any("too hot" in p for p in wheat.problems)


def test_dry_season_needs_water(history_factory, crops):
    climate = Climate(history_factory(mean_c=22, swing_c=3, rain_mm_per_year=800))
    winter = date(2026, 11, 1)
    rainfed = score_crop(crops["chickpea"], climate, winter, None, irrigated=False)
    watered = score_crop(crops["chickpea"], climate, winter, None, irrigated=True)
    assert rainfed.score < 0.3 and any("too little rain" in p for p in rainfed.problems)
    assert watered.score > 0.8 and watered.irrigation > 50
    assert any("water it" in g or "soil moisture" in g for g in watered.good)


def test_frost_lowers_the_score(history_factory, crops):
    # Spring planting: days warm enough for tomato, but in the frosty climate nights drop below 0°C.
    mild = Climate(history_factory(mean_c=22, swing_c=6, min_gap_c=6))
    frosty = Climate(history_factory(mean_c=22, swing_c=6, min_gap_c=19))
    start = date(2026, 3, 1)
    assert (score_crop(crops["tomato"], frosty, start, None, True).score
            < score_crop(crops["tomato"], mild, start, None, True).score)
    assert any("frost" in p for p in score_crop(crops["tomato"], frosty, start, None, True).problems)


def test_apple_needs_winter_chill(history_factory, crops):
    cold = Climate(history_factory(mean_c=12, swing_c=10, min_gap_c=8))
    warm = Climate(history_factory(mean_c=25, swing_c=3))
    assert score_crop(crops["apple"], cold, TODAY, None, True).score > 0.6
    warm_apple = score_crop(crops["apple"], warm, TODAY, None, True)
    assert warm_apple.score < 0.2 and any("cold winters" in p for p in warm_apple.problems)


def test_soil_adjusts_but_does_not_rule_out(history_factory, crops):
    climate = Climate(history_factory(mean_c=27, swing_c=2, rain_mm_per_year=2500))
    good = score_crop(crops["rice"], climate, TODAY, Soil("t", ph=6.5, texture_group="medium"), False)
    alkaline = score_crop(crops["rice"], climate, TODAY, Soil("t", ph=8.5, texture_group="medium"), False)
    assert 0.5 < alkaline.score < good.score
    assert any("alkaline" in p for p in alkaline.problems)


def test_ranking_and_best_month(history_factory, crops):
    history = history_factory(mean_c=26, swing_c=4, rain_mm_per_year=1000)
    winter = date(2026, 11, 7)
    rainfed = rank_crops(list(crops.values()), history, winter, None, irrigated=False)
    assert [r.score for r in rainfed] == sorted((r.score for r in rainfed), reverse=True)
    month, best = best_planting_month(rainfed)
    assert month.month in (5, 6, 7) and best   # plant when the rains come
    annual = next(r for r in rainfed if r.crop.key == "sorghum")
    assert len(annual.monthly) == 12 and annual.best_start[0] is not None


def test_history_too_short_gives_no_score(history_factory, crops):
    climate = Climate(history_factory(start="2026-01-01"))
    assert score_crop(crops["mango"], climate, TODAY, None, False) is None


def test_labels():
    assert describe_score(0.9) == "Very good" and describe_score(0.1) == "Not suitable"
    assert months_label(date(2026, 11, 7), 90) == "Nov to Feb"
    assert months_label(date(2026, 11, 7), 365) == "all year"


def test_unknown_texture_group_is_neutral(crops):
    maize = replace(crops["maize"], texture_best=frozenset(), texture_ok=frozenset())
    from agrismart.field.suitability import texture_factor
    assert texture_factor(maize, "heavy") == 1.0
    assert texture_factor(crops["watermelon"], "heavy") < 1.0
