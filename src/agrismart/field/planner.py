"""The field planner: from a location to weather, soil, crops to plant and a watering plan.

Fetches run in parallel and are cached (forecast 30 min, history 1 day, soil 1 week) so the
page stays quick when the farmer changes a setting. The forecast and weather history are
required; soil and the place name are optional (the farmer can pick a soil type instead).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import pandas as pd

from agrismart.config import CACHE_FORECAST_S, CACHE_HISTORY_S, CACHE_SOIL_S
from agrismart.field import location as loc
from agrismart.field import soil as soil_mod
from agrismart.field import weather
from agrismart.field.http import ServiceError
from agrismart.field.location import Location
from agrismart.field.soil import Soil
from agrismart.field.suitability import Crop, CropScore, best_planting_month, load_crops, rank_crops
from agrismart.logging_setup import get_logger
from agrismart.utils.cache import ttl_cache

log = get_logger(__name__)


def _key(lat: float, lon: float) -> tuple[float, float]:
    return round(float(lat), 3), round(float(lon), 3)   # about 100 m


@ttl_cache(CACHE_FORECAST_S)
def _forecast(lat: float, lon: float) -> weather.Forecast:
    return weather.get_forecast(lat, lon)


@ttl_cache(CACHE_HISTORY_S, maxsize=32)
def _history(lat: float, lon: float, today: date) -> pd.DataFrame:
    return weather.get_history(lat, lon, today)


@ttl_cache(CACHE_SOIL_S)
def _soil(lat: float, lon: float) -> Soil | None:
    return soil_mod.get_soil(lat, lon)


@ttl_cache(CACHE_SOIL_S)
def _place(lat: float, lon: float) -> str:
    return loc.place_name(lat, lon)


@dataclass(frozen=True)
class FieldData:
    location: Location
    place: str
    forecast: weather.Forecast
    history: pd.DataFrame
    soil: Soil | None
    soil_message: str          # why soil data is missing, if it is


def gather(location: Location, today: date) -> FieldData:
    """Fetch everything for the location. Raises ServiceError only if the weather can't be fetched."""
    lat, lon = _key(location.lat, location.lon)
    with ThreadPoolExecutor(max_workers=4) as pool:
        forecast = pool.submit(_forecast, lat, lon)
        history = pool.submit(_history, lat, lon, today)
        soil = pool.submit(_soil, lat, lon)
        place = pool.submit(_place, lat, lon) if not location.label else None
        forecast, history = forecast.result(), history.result()
        try:
            soil, soil_message = soil.result(), ""
            if soil is None:
                soil_message = ("The soil map has no data for this spot (it leaves out towns, rivers and lakes). "
                                "Choose your soil type below.")
        except ServiceError as e:
            soil, soil_message = None, f"{e} You can choose your soil type below instead."
        try:
            name = location.label or place.result()
        except ServiceError:
            name = ""
    return FieldData(location, name, forecast, history, soil, soil_message)


@ttl_cache(24 * 3600, maxsize=1)
def crops() -> list[Crop]:
    return load_crops()


@dataclass(frozen=True)
class Recommendations:
    rainfed: list[CropScore]
    irrigated: list[CropScore]
    rain_season: tuple[date, list[tuple[Crop, float]]] | None   # best coming month to plant on rain alone

    def for_mode(self, irrigated: bool) -> list[CropScore]:
        return self.irrigated if irrigated else self.rainfed

    def extra_with_water(self, top: int, min_score: float = 0.6) -> list[CropScore]:
        """Crops that do well with watering but not on rain alone."""
        rainfed_ok = {r.crop.key for r in self.rainfed if r.score >= min_score}
        return [r for r in self.irrigated if r.score >= min_score and r.crop.key not in rainfed_ok][:top]


@ttl_cache(CACHE_HISTORY_S, maxsize=64)
def _recommend(lat: float, lon: float, today: date, soil: Soil | None) -> Recommendations:
    history = _history(lat, lon, today)
    rainfed = rank_crops(crops(), history, today, soil, irrigated=False)
    irrigated = rank_crops(crops(), history, today, soil, irrigated=True)
    return Recommendations(rainfed, irrigated, best_planting_month(rainfed))


def recommend(data: FieldData, soil: Soil | None, today: date) -> Recommendations:
    return _recommend(*_key(data.location.lat, data.location.lon), today, soil)


def summary_for_advisor(data: FieldData, soil: Soil | None, picks: list[CropScore], irrigated: bool,
                        today: date, with_water: list[CropScore] | None = None,
                        rain_season: tuple[date, list[tuple[Crop, float]]] | None = None) -> dict:
    """The facts the AI advisor gets: plain numbers only, no raw tables."""
    outlook = weather.season_outlook(data.history, today)
    extra = {}
    if with_water:
        extra["good_with_watering"] = [{"crop": r.label, "score": round(r.score, 2),
                                        "watering_needed_mm": round(r.irrigation)} for r in with_water]
    if rain_season:
        extra["best_month_on_rain_alone"] = {"month": f"{rain_season[0]:%B}",
                                             "crops": [c.label for c, _ in rain_season[1]]}
    return extra | {
        "place": data.place or data.location.coords,
        "date": today.isoformat(),
        "weather_now": f"{data.forecast.current.temperature:.0f}°C, humidity {data.forecast.current.humidity:.0f}%",
        "next_7_days_rain_mm": round(sum(d.rain for d in data.forecast.days), 1),
        "next_4_months_typical": outlook,
        "yearly_rain_mm": round(weather.yearly_rain(data.history)),
        "soil": None if soil is None else {
            "source": soil.source, "ph": soil.ph, "texture": soil.texture or soil.texture_group,
            "organic_carbon_percent": soil.organic_carbon, "fertility": soil.fertility_label},
        "can_irrigate": irrigated,
        "top_crops": [{"crop": p.label, "score": round(p.score, 2), "season_days": p.season_days,
                       "season_rain_mm": round(p.season_rain), "watering_needed_mm": round(p.irrigation),
                       "good": p.good, "problems": p.problems} for p in picks],
    }
