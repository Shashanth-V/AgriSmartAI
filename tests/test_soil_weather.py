"""Soil and weather parsing, with the web services replaced by canned answers."""
from datetime import date, timedelta

import pytest
import requests

from agrismart.field import http, soil, weather
from agrismart.field.http import ServiceError


@pytest.mark.parametrize("sand,silt,clay,expected", [
    (92, 4, 4, "sand"), (80, 12, 8, "loamy sand"), (65, 25, 10, "sandy loam"), (40, 40, 20, "loam"),
    (20, 65, 15, "silt loam"), (5, 88, 7, "silt"), (60, 12, 28, "sandy clay loam"), (35, 33, 32, "clay loam"),
    (10, 58, 32, "silty clay loam"), (50, 5, 45, "sandy clay"), (5, 47, 48, "silty clay"), (20, 20, 60, "clay"),
])
def test_texture_triangle(sand, silt, clay, expected):
    assert soil.texture_class(sand, silt, clay) == expected


def test_labels():
    assert soil.ph_label(5.0) == "strongly acidic" and soil.ph_label(7.0) == "neutral"
    assert soil.ph_label(None) == "unknown"
    assert soil.Soil("x", organic_carbon=0.4).fertility_label == "low"
    assert soil.Soil("x", organic_carbon=0.8).fertility_label == "high"


def _layer(name, values):
    depths = zip(soil.DEPTHS, values, strict=True)
    return {"name": name, "depths": [{"label": d, "values": {"mean": v}} for d, v in depths]}


def test_soilgrids_parsing_and_weighted_average(monkeypatch):
    answer = {"properties": {"layers": [
        _layer("phh2o", [60, 66, 70]), _layer("clay", [350, 350, 350]), _layer("sand", [300, 300, 300]),
        _layer("silt", [350, 350, 350]), _layer("soc", [150, 100, 50]), _layer("nitrogen", [150, 120, 90]),
        _layer("cec", [200, 200, 200])]}}
    monkeypatch.setattr(soil, "get_json", lambda *a, **k: answer)
    s = soil.get_soil(12.5, 76.9)
    assert s.ph == pytest.approx((6.0 * 5 + 6.6 * 10 + 7.0 * 15) / 30, abs=0.01)
    assert s.texture == "clay loam" and s.texture_group == "medium"
    assert s.organic_carbon == pytest.approx((1.5 * 5 + 1.0 * 10 + 0.5 * 15) / 30, abs=0.01)
    assert s.distance_km == 0


def test_soilgrids_tries_nearby_points_when_spot_is_unmapped(monkeypatch):
    calls = []
    empty = {"properties": {"layers": [_layer("phh2o", [None, None, None])]}}
    full = {"properties": {"layers": [_layer("phh2o", [70, 70, 70]), _layer("clay", [100, 100, 100]),
                                      _layer("sand", [700, 700, 700]), _layer("silt", [200, 200, 200])]}}

    def fake(url, params, **kwargs):
        calls.append(params)
        return empty if len(calls) < 3 else full

    monkeypatch.setattr(soil, "get_json", fake)
    s = soil.get_soil(12.5, 76.9, pause_s=0)
    assert len(calls) == 3 and s.distance_km == 2.0 and s.texture_group == "light"


def test_soilgrids_no_data_anywhere(monkeypatch):
    monkeypatch.setattr(soil, "get_json", lambda *a, **k: {"properties": {"layers": []}})
    assert soil.get_soil(0.5, 0.5, pause_s=0) is None


def test_http_errors_become_friendly(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("no route")
    monkeypatch.setattr(http.requests, "get", boom)
    with pytest.raises(ServiceError, match="internet"):
        http.get_json("https://example.invalid", service="weather service")

    class Busy:
        status_code = 429
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: Busy())
    with pytest.raises(ServiceError, match="busy"):
        http.get_json("https://example.invalid", service="weather service")


FORECAST = {
    "elevation": 672.0, "timezone": "Asia/Kolkata",
    "current": {"time": "2026-11-07T09:30", "temperature_2m": 25.6, "relative_humidity_2m": 69, "precipitation": 0,
                "weather_code": 3, "wind_speed_10m": 13.8},
    "daily": {"time": [(date(2026, 10, 24) + timedelta(days=d)).isoformat() for d in range(21)],
              "weather_code": [3] * 21, "temperature_2m_max": [30] * 21, "temperature_2m_min": [20] * 21,
              "precipitation_sum": [0] * 13 + [5, 1.5, 1.7, 8.3, 3.2, 0, None, 0],
              "precipitation_probability_max": [0] * 13 + [80, 76, 69, 62, 45, 13, None, 29],
              "et0_fao_evapotranspiration": [4] * 21},
}


def test_forecast_parsing_splits_past_days(monkeypatch):
    monkeypatch.setattr(weather, "get_json", lambda *a, **k: FORECAST)
    f = weather.get_forecast(12.5, 76.9)
    assert len(f.past) == weather.PAST_DAYS and len(f.days) == 7
    assert f.days[0].date == date(2026, 11, 7) and f.days[0].rain == 1.5
    assert f.past[-1].rain == 5 and f.days[5].rain == 0.0   # missing values become 0
    assert weather.describe(3) == ("Cloudy", "☁️") and weather.describe("x")[0] == "Unknown"


def test_history_parsing(monkeypatch, history_factory):
    h = history_factory()
    daily = {"time": [d.date().isoformat() for d in h.index]}
    for api_name, col in weather.HISTORY_COLUMNS.items():
        daily[api_name] = h[col].tolist()
    daily["temperature_2m_mean"][10] = None   # a gap gets filled
    monkeypatch.setattr(weather, "get_json", lambda *a, **k: {"daily": daily})
    out = weather.get_history(12.5, 76.9, date(2026, 11, 7))
    assert not out.isna().any().any() and len(out) == len(h)
    assert weather.yearly_rain(out) == pytest.approx(1200, rel=0.05)
    assert set(weather.season_outlook(out, date(2026, 11, 7))) == {"temperature", "humidity", "rain",
                                                                    "rain_per_month"}


def test_history_too_short(monkeypatch):
    monkeypatch.setattr(weather, "get_json", lambda *a, **k: {"daily": {
        "time": ["2026-01-01"], **{k: [1.0] for k in weather.HISTORY_COLUMNS}}})
    with pytest.raises(ServiceError, match="enough past weather"):
        weather.get_history(1, 1, date(2026, 11, 7))
