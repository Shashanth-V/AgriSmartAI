"""Live weather, the 7-day forecast and past daily weather, from Open-Meteo (free, no key needed).

The past few years of daily weather stand in for the local climate: the crop scores look at
what the weather did over the coming months in each of those years.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from agrismart.config import CLIMATE_YEARS, FORECAST_DAYS
from agrismart.field.http import ServiceError, get_json

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ARCHIVE_DELAY_DAYS = 7   # the archive lags a few days behind today

# WMO weather codes used by Open-Meteo
_CODES = {
    0: ("Clear sky", "☀️"), 1: ("Mostly clear", "🌤️"), 2: ("Partly cloudy", "⛅"), 3: ("Cloudy", "☁️"),
    45: ("Fog", "🌫️"), 48: ("Fog", "🌫️"), 51: ("Light drizzle", "🌦️"), 53: ("Drizzle", "🌦️"),
    55: ("Heavy drizzle", "🌧️"), 56: ("Freezing drizzle", "🌧️"), 57: ("Freezing drizzle", "🌧️"),
    61: ("Light rain", "🌦️"), 63: ("Rain", "🌧️"), 65: ("Heavy rain", "🌧️"), 66: ("Freezing rain", "🌧️"),
    67: ("Freezing rain", "🌧️"), 71: ("Light snow", "🌨️"), 73: ("Snow", "🌨️"), 75: ("Heavy snow", "❄️"),
    77: ("Snow grains", "🌨️"), 80: ("Rain showers", "🌦️"), 81: ("Rain showers", "🌧️"),
    82: ("Violent rain showers", "⛈️"), 85: ("Snow showers", "🌨️"), 86: ("Snow showers", "🌨️"),
    95: ("Thunderstorm", "⛈️"), 96: ("Thunderstorm with hail", "⛈️"), 99: ("Thunderstorm with hail", "⛈️"),
}


def describe(code) -> tuple[str, str]:
    try:
        return _CODES.get(int(code), ("Unknown", "🌡️"))
    except (TypeError, ValueError):
        return ("Unknown", "🌡️")


@dataclass(frozen=True)
class Current:
    time: str
    temperature: float
    humidity: float
    rain: float
    wind_speed: float
    weather_code: int


@dataclass(frozen=True)
class Day:
    date: date
    weather_code: int
    t_max: float
    t_min: float
    rain: float          # mm
    rain_chance: float   # %
    et0: float           # mm of water a grass field loses to the air that day (FAO-56 reference)


@dataclass(frozen=True)
class Forecast:
    current: Current
    days: list[Day]          # today and the coming days
    past: list[Day]          # the last few days (for how wet the soil is now)
    elevation: float
    timezone: str


def _num(value, default: float = 0.0) -> float:
    return default if value is None else float(value)


PAST_DAYS = 14   # recent days, to judge how dry the soil is now


def get_forecast(lat: float, lon: float, days: int = FORECAST_DAYS) -> Forecast:
    data = get_json(FORECAST_URL, {
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": days, "past_days": PAST_DAYS,
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,et0_fao_evapotranspiration",
    }, service="weather service")
    try:
        c, d = data["current"], data["daily"]
        current = Current(c["time"], _num(c["temperature_2m"]), _num(c["relative_humidity_2m"]),
                          _num(c["precipitation"]), _num(c["wind_speed_10m"]), int(_num(c["weather_code"])))
        all_days = [
            Day(date.fromisoformat(t), int(_num(code)), _num(tx), _num(tn), _num(p), _num(pp), _num(et))
            for t, code, tx, tn, p, pp, et in zip(
                d["time"], d["weather_code"], d["temperature_2m_max"], d["temperature_2m_min"],
                d["precipitation_sum"], d["precipitation_probability_max"], d["et0_fao_evapotranspiration"],
                strict=True)
        ]
    except (KeyError, TypeError, ValueError) as e:
        raise ServiceError("The weather service sent an incomplete forecast. Try again later.") from e
    past, upcoming = all_days[:PAST_DAYS], all_days[PAST_DAYS:]
    if not upcoming:
        raise ServiceError("The weather service sent an empty forecast. Try again later.")
    return Forecast(current, upcoming, past, _num(data.get("elevation")), data.get("timezone", ""))


HISTORY_COLUMNS = {
    "temperature_2m_mean": "tmean", "temperature_2m_min": "tmin", "temperature_2m_max": "tmax",
    "precipitation_sum": "rain", "relative_humidity_2m_mean": "humidity", "et0_fao_evapotranspiration": "et0",
}


def get_history(lat: float, lon: float, today: date, years: int = CLIMATE_YEARS) -> pd.DataFrame:
    """Daily weather for the past `years` years plus one, indexed by date (columns: HISTORY_COLUMNS values)."""
    end = today - timedelta(days=ARCHIVE_DELAY_DAYS)
    start = date(end.year - years - 1, end.month, 1)
    data = get_json(ARCHIVE_URL, {
        "latitude": lat, "longitude": lon, "timezone": "auto",
        "start_date": start.isoformat(), "end_date": end.isoformat(), "daily": ",".join(HISTORY_COLUMNS),
    }, service="weather history service", timeout=40)
    try:
        daily = data["daily"]
        df = pd.DataFrame({new: daily[old] for old, new in HISTORY_COLUMNS.items()},
                          index=pd.to_datetime(daily["time"])).astype(float)
    except (KeyError, TypeError, ValueError) as e:
        raise ServiceError("The weather history service sent incomplete data. Try again later.") from e
    df = df.interpolate(limit=10, limit_direction="both")
    if df[["tmean", "rain"]].isna().mean().max() > 0.1 or len(df) < 365 * 2:
        raise ServiceError("There isn't enough past weather data for this place to suggest crops.")
    df["rain"] = df["rain"].fillna(0.0)
    df["tmin"] = df["tmin"].fillna(df["tmean"])
    df["tmax"] = df["tmax"].fillna(df["tmean"])
    df["et0"] = df["et0"].fillna(df["et0"].mean())
    return df


def season_outlook(history: pd.DataFrame, today: date, months: int = 4) -> dict[str, float]:
    """What the next few months were like on average in past years: temperature, humidity, rain."""
    rows = []
    for k in range(1, CLIMATE_YEARS + 1):
        start = pd.Timestamp(today) - pd.DateOffset(years=k)
        window = history.loc[start:start + pd.DateOffset(months=months) - pd.Timedelta(days=1)]
        if len(window) > 25 * months:
            rows.append({"temperature": window.tmean.mean(), "humidity": window.humidity.mean(),
                         "rain": window.rain.sum(), "rain_per_month": window.rain.sum() / months})
    if not rows:
        return {}
    return pd.DataFrame(rows).mean().round(1).to_dict()


def yearly_rain(history: pd.DataFrame) -> float:
    full_years = history.rain.resample("YE").agg(["sum", "count"])
    full_years = full_years[full_years["count"] >= 360]
    return float(full_years["sum"].mean()) if len(full_years) else float(history.rain.mean() * 365)
