"""Weekly watering plan and the planner's error handling, with no network."""
from datetime import date, timedelta

import pytest

from agrismart.field import planner
from agrismart.field.http import ServiceError
from agrismart.field.location import Location
from agrismart.field.soil import Soil
from agrismart.field.suitability import load_crops
from agrismart.field.water import ACRE_M2, STAGES, stage_kc, weekly_plan
from agrismart.field.weather import Current, Day, Forecast

CROPS = {c.key: c for c in load_crops()}


def forecast(rain=(0,) * 7, chance=(0,) * 7, et0=5.0, past_rain=(0,) * 11 + (30, 0, 0), t_max=30.0) -> Forecast:
    """Default: a good soaking 3 days ago, dry since."""
    start = date(2026, 11, 7)
    days = [Day(start + timedelta(days=i), 3, t_max, 20, r, c, et0)
            for i, (r, c) in enumerate(zip(rain, chance, strict=True))]
    past = [Day(start - timedelta(days=len(past_rain) - i), 3, t_max, 20, r, 0, et0) for i, r in enumerate(past_rain)]
    return Forecast(Current("now", 25, 60, 0, 10, 3), days, past, 600, "Asia/Kolkata")


def test_dry_week_needs_water():
    plan = weekly_plan(forecast(), CROPS["tomato"], "Flowering or fruiting", "medium")
    assert plan.water_mm > 0 and plan.waterings >= 1
    assert plan.litres_per_acre == pytest.approx(plan.water_mm * ACRE_M2)
    assert plan.crop_use == pytest.approx(7 * 5.0 * CROPS["tomato"].kc_mid, abs=0.5)


def test_rainy_week_needs_no_water():
    plan = weekly_plan(forecast(rain=(25,) * 7, chance=(90,) * 7), CROPS["tomato"], "Flowering or fruiting", "medium")
    assert plan.water_mm == 0 and any("No watering" in t for t in plan.tips)


def test_waits_for_expected_rain():
    plan = weekly_plan(forecast(rain=(0, 0, 0, 40, 0, 0, 0), chance=(0, 0, 0, 90, 0, 0, 0)),
                       CROPS["maize"], "Flowering or fruiting", "light")
    assert any(d.note.startswith("Wait") for d in plan.days)


def test_sandy_soil_waters_more_often_than_clay():
    sandy = weekly_plan(forecast(), CROPS["maize"], "Flowering or fruiting", "light")
    clay = weekly_plan(forecast(), CROPS["maize"], "Flowering or fruiting", "heavy")
    assert sandy.waterings > clay.waterings


def test_paddy_is_topped_up_daily():
    plan = weekly_plan(forecast(), CROPS["rice"], "Growing fast (new leaves and stems)", "heavy")
    assert plan.waterings == 7 and any("standing" in t for t in plan.tips)


def test_dry_fortnight_means_water_now():
    """No good rain in two weeks and the farmer doesn't know: the soil is already dry."""
    plan = weekly_plan(forecast(past_rain=(0,) * 14), CROPS["chickpea"], "Growing fast (new leaves and stems)",
                       "medium")
    assert plan.days[0].note == "Water today"


def test_farmer_says_when_field_was_soaked():
    dry = forecast(past_rain=(0,) * 14)
    yesterday = weekly_plan(dry, CROPS["chickpea"], "Growing fast (new leaves and stems)", "medium", 1)
    long_ago = weekly_plan(dry, CROPS["chickpea"], "Growing fast (new leaves and stems)", "medium", 14)
    assert yesterday.days[0].water_mm == 0 and long_ago.days[0].water_mm > 0


def test_stage_kc():
    tomato = CROPS["tomato"]
    values = [stage_kc(tomato, s) for s in STAGES]
    assert values[0] == tomato.kc_ini and values[2] == tomato.kc_mid and values[3] == tomato.kc_end
    assert stage_kc(CROPS["mango"], "Just sown or young seedlings") == CROPS["mango"].kc_mid


def test_hot_days_tip():
    plan = weekly_plan(forecast(t_max=38), CROPS["okra"], "Flowering or fruiting", None)
    assert any("Hot days" in t for t in plan.tips)


@pytest.fixture
def offline(monkeypatch, history_factory):
    for fn in (planner._forecast, planner._history, planner._soil, planner._place, planner._recommend):
        fn.cache_clear()
    monkeypatch.setattr(planner, "_forecast", lambda lat, lon: forecast())
    monkeypatch.setattr(planner, "_history", lambda lat, lon, today: history_factory())
    monkeypatch.setattr(planner, "_place", lambda lat, lon: "Mandya, Karnataka, India")
    return monkeypatch


def test_gather_with_everything(offline):
    offline.setattr(planner, "_soil", lambda lat, lon: Soil("map", ph=6.8, texture_group="medium"))
    data = planner.gather(Location(12.5, 76.9, "device"), date(2026, 11, 7))
    assert data.place == "Mandya, Karnataka, India" and data.soil.ph == 6.8 and not data.soil_message
    recs = planner.recommend(data, data.soil, date(2026, 11, 7))
    assert recs.rainfed and recs.irrigated
    summary = planner.summary_for_advisor(data, data.soil, recs.irrigated[:3], True, date(2026, 11, 7))
    assert summary["place"] == "Mandya, Karnataka, India" and len(summary["top_crops"]) == 3


def test_gather_survives_soil_service_failure(offline):
    def down(lat, lon):
        raise ServiceError("The soil map service is busy right now.")
    offline.setattr(planner, "_soil", down)
    data = planner.gather(Location(12.5, 76.9, "search", "My village"), date(2026, 11, 7))
    assert data.soil is None and "choose your soil type" in data.soil_message
    assert data.place == "My village"


def test_gather_needs_weather(offline):
    def down(lat, lon):
        raise ServiceError("Couldn't reach the weather service.")
    offline.setattr(planner, "_forecast", down)
    offline.setattr(planner, "_soil", lambda lat, lon: None)
    with pytest.raises(ServiceError):
        planner.gather(Location(12.5, 76.9, "device"), date(2026, 11, 7))
