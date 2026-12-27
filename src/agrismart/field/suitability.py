"""Which crops suit a field if planted now: the FAO EcoCrop method, run on the past years' daily weather.

For each crop and each of the last few years, starting on today's date in that year:

- Temperature: each day gets a score from 0 to 1 (0 outside the crop's absolute range,
  1 inside its optimal range, a straight line in between). An annual crop needs GMIN fully
  suitable days; the longer it takes to collect them (up to GMAX days), the lower the score.
  A perennial's score is its average over a year (for crops that need winter chill, over
  the warm months only). Each night below the crop's killing temperature costs 10% (0°C when
  EcoCrop gives none), and afternoons above its maximum cost up to half the score.
  Method after OpenCLIM's EcoCrop model (github.com/OpenCLIM/ecocrop) and Hijmans et al. (2001).
- Rain: the season's rain, plus water left in the soil by recent rain, is scored against the
  crop's absolute and optimal rainfall range. With irrigation, too little rain doesn't count
  against a crop; the watering it needs is reported instead.

Score = the lower of the temperature and rain scores (the limiting factor), times soil
factors: pH (down to 0.7 inside the crop's absolute range, 0.3 outside it) and texture
(0.85 for an acceptable texture, 0.6 for a poor one). Averaged over the past years.
EcoCrop is a climate model, so soil adjusts the score rather than ruling crops out.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from agrismart.config import CLIMATE_YEARS, CROP_TABLE_PATH
from agrismart.field.soil import Soil

STORED_WATER_MM = {"heavy": 150, "medium": 120, "light": 60, None: 90}  # water the root zone can hold (FAO-56)
STORED_SHARE = 0.5          # share of the last 60 days' rain still in the soil at sowing (capped by the above)
DEFAULT_KILLING_TEMP = 0.0  # most crops are damaged by frost; used when EcoCrop gives no killing temperature
FROST_PENALTY = 0.1         # score lost per night below the killing temperature
HEAT_PENALTY = 0.5          # score lost if every afternoon of the season is hotter than the crop's maximum
CHILL_TMIN = 5.0            # crops that need winter chill: the coldest month's average night must be below this
WARM_DAYS = 214             # crops that need winter chill are scored on their warmest 7 months
MIN_SEASON_SPREAD = 20      # days; keeps the score from collapsing for crops with GMIN close to GMAX
PADDY_SEEPAGE_MM_DAY = 3    # water lost downward from a flooded paddy each day
PADDY_PREP_MM = 150         # water to soak and puddle a paddy before transplanting
TEXTURE_FACTORS = (1.0, 0.85, 0.6)   # best texture, acceptable texture, other
PH_FLOOR, PH_OUTSIDE = 0.7, 0.3


@dataclass(frozen=True)
class Crop:
    key: str
    name: str
    local_name: str
    scientific_name: str
    group: str
    tmin: float
    topmn: float
    topmx: float
    tmax: float
    ktmp: float
    rmin: float
    ropmn: float
    ropmx: float
    rmax: float
    phmin: float
    phopmn: float
    phopmx: float
    phmax: float
    texture_best: frozenset[str]
    texture_ok: frozenset[str]
    gmin: int
    gmax: int
    perennial: bool
    needs_chill: bool
    paddy: bool
    kc_ini: float
    kc_mid: float
    kc_end: float

    @property
    def label(self) -> str:
        return self.name if self.local_name.lower() == self.name.lower() else f"{self.name} ({self.local_name})"


def _textures(value) -> frozenset[str]:
    return frozenset() if pd.isna(value) else frozenset(t.strip() for t in str(value).split(","))


def load_crops(path: Path = CROP_TABLE_PATH) -> list[Crop]:
    df = pd.read_csv(path)
    crops = []
    for r in df.to_dict("records"):
        crops.append(Crop(
            key=r["key"], name=r["name"], local_name=r["local_name"], scientific_name=r["scientific_name"],
            group=r["group"], tmin=r["tmin"], topmn=r["topmn"], topmx=r["topmx"], tmax=r["tmax"],
            ktmp=DEFAULT_KILLING_TEMP if pd.isna(r["ktmp"]) else float(r["ktmp"]),
            rmin=r["rmin"], ropmn=r["ropmn"], ropmx=r["ropmx"], rmax=r["rmax"],
            phmin=r["phmin"], phopmn=r["phopmn"], phopmx=r["phopmx"], phmax=r["phmax"],
            texture_best=_textures(r["texture_best"]), texture_ok=_textures(r["texture_ok"]),
            gmin=int(r["gmin"]), gmax=int(r["gmax"]), perennial=bool(r["perennial"]),
            needs_chill=bool(r["needs_chill"]), paddy=bool(r["paddy"]),
            kc_ini=r["kc_ini"], kc_mid=r["kc_mid"], kc_end=r["kc_end"],
        ))
    return crops


def ramp(x, lo: float, opt_lo: float, opt_hi: float, hi: float):
    """0 outside [lo, hi], 1 inside [opt_lo, opt_hi], a straight line in between. Works on arrays."""
    x = np.asarray(x, dtype=float)
    up = np.clip((x - lo) / max(opt_lo - lo, 1e-9), 0, 1)
    down = np.clip((hi - x) / max(hi - opt_hi, 1e-9), 0, 1)
    return np.minimum(up, down)


def ph_factor(crop: Crop, ph: float | None) -> float:
    if ph is None:
        return 1.0
    if not crop.phmin <= ph <= crop.phmax:
        return PH_OUTSIDE
    return PH_FLOOR + (1 - PH_FLOOR) * float(ramp(ph, crop.phmin, crop.phopmn, crop.phopmx, crop.phmax))


def texture_factor(crop: Crop, texture_group: str | None) -> float:
    if texture_group is None or not (crop.texture_best or crop.texture_ok):
        return 1.0
    if texture_group in crop.texture_best or "wide" in crop.texture_best:
        return TEXTURE_FACTORS[0]
    if texture_group in crop.texture_ok or "wide" in crop.texture_ok:
        return TEXTURE_FACTORS[1]
    return TEXTURE_FACTORS[2]


def kc_curve(crop: Crop, days: int) -> np.ndarray:
    """FAO-56 crop coefficient for each day of the season (initial 15%, development 25%, mid 35%, late 25%)."""
    if crop.perennial:
        return np.full(days, crop.kc_mid)
    t = np.arange(days) / max(days - 1, 1)
    return np.interp(t, [0, 0.15, 0.40, 0.75, 1.0], [crop.kc_ini, crop.kc_ini, crop.kc_mid, crop.kc_mid, crop.kc_end])


def effective_rain(rain) -> np.ndarray:
    """Rain that actually reaches the roots: small showers mostly evaporate, some heavy rain runs off."""
    return np.maximum(0.8 * np.asarray(rain, dtype=float) - 2.0, 0.0)


def irrigation_need(crop_use: np.ndarray, rain: np.ndarray, stored: float = 0.0) -> float:
    """Watering needed (mm): crop water use not covered by effective rain, in 10-day blocks."""
    gap = 0.0
    for i in range(0, len(crop_use), 10):
        gap += max(0.0, crop_use[i:i + 10].sum() - effective_rain(rain[i:i + 10]).sum())
    return max(0.0, gap - stored)


class Climate:
    """Daily weather history as arrays, for fast season slicing."""

    def __init__(self, history: pd.DataFrame):
        dates = history.index.normalize()
        self.first, self.last = dates[0], dates[-1]
        self.tmean = history.tmean.to_numpy()
        self.tmin = history.tmin.to_numpy()
        self.tmax = history.tmax.to_numpy()
        self.rain = history.rain.to_numpy()
        self.et0 = history.et0.to_numpy()
        self.coldest_month_tmin = float(history.tmin.groupby(history.index.month).mean().min())

    def past_starts(self, start: date, length: int, years: int = CLIMATE_YEARS) -> list[int]:
        """Index of `start`'s month and day in up to `years` past years whose season fits in the history."""
        starts = []
        for k in range(1, years + 4):
            s = pd.Timestamp(start) - pd.DateOffset(years=k)
            if s - pd.Timedelta(days=60) < self.first:
                break
            if s + pd.Timedelta(days=length - 1) <= self.last:
                starts.append(int((s - self.first).days))
            if len(starts) == years:
                break
        return starts


@dataclass
class _Season:
    temp: float
    rain_score: float
    days: int
    mean_temp: float
    rain: float
    stored: float
    frost_nights: int
    hot_share: float
    water_use: float
    irrigation: float


def _season(crop: Crop, c: Climate, i: int, irrigated: bool, texture_group: str | None) -> _Season:
    length = 365 if crop.perennial else crop.gmax
    d = ramp(c.tmean[i:i + length], crop.tmin, crop.topmn, crop.topmx, crop.tmax)
    if crop.perennial:
        days = 365
        temp = float(np.sort(d)[-WARM_DAYS:].mean() if crop.needs_chill else d.mean())
    else:
        reached = np.nonzero(np.cumsum(d) >= crop.gmin - 1e-6)[0]
        if len(reached):
            days = int(reached[0]) + 1
            spread = max(crop.gmax - crop.gmin, MIN_SEASON_SPREAD)
            temp = float(np.clip(1 - (days - crop.gmin) / spread, 0, 1))
        else:
            days, temp = crop.gmin, 0.0
    sl = slice(i, i + days)
    # Dormant temperate trees survive winter frost; for them frost isn't counted.
    frost_nights = 0 if crop.needs_chill else int((c.tmin[sl] < crop.ktmp).sum())
    hot_share = float((c.tmax[sl] > crop.tmax).mean())
    temp = max(0.0, temp - FROST_PENALTY * frost_nights - HEAT_PENALTY * hot_share)

    rain = float(c.rain[sl].sum())
    recent_rain = float(c.rain[i - 60:i].sum())
    stored = 0.0 if crop.perennial else min(STORED_WATER_MM[texture_group], STORED_SHARE * recent_rain)
    water = rain + stored
    rain_score = float(ramp(water, crop.rmin, crop.ropmn, crop.ropmx, crop.rmax))
    if irrigated and water < crop.ropmn:
        rain_score = 1.0

    crop_use = kc_curve(crop, days) * c.et0[sl]
    water_use = float(crop_use.sum())
    irrigation = irrigation_need(crop_use, c.rain[sl], stored)
    if crop.paddy:
        water_use += PADDY_SEEPAGE_MM_DAY * days + PADDY_PREP_MM
        irrigation = max(0.0, water_use - float(effective_rain(c.rain[sl]).sum()) - stored)
    return _Season(temp, rain_score, days, float(c.tmean[sl].mean()), rain, stored, frost_nights, hot_share,
                   water_use, irrigation)


@dataclass(frozen=True)
class CropScore:
    crop: Crop
    score: float                  # 0..1
    temp: float
    rain: float
    ph: float
    texture: float
    season_days: int
    season_temp: float            # °C, average over the season
    season_rain: float            # mm of rain in the season, average over past years
    water_use: float              # mm of water the crop uses over the season (FAO-56)
    irrigation: float             # mm of watering needed beyond rain
    good: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    monthly: tuple[tuple[date, float], ...] = ()   # score if planted on the 1st of each coming month
    years: int = 0

    @property
    def label(self) -> str:
        return self.crop.label

    @property
    def best_start(self) -> tuple[date | None, float]:
        """Best of the coming months to plant, if clearly better than now."""
        if not self.monthly:
            return None, self.score
        start, best = max(self.monthly, key=lambda m: m[1])
        return (start, best) if best > self.score + 0.05 else (None, self.score)


def _explain(crop: Crop, seasons: list[_Season], temp: float, rain: float, ph: float, ph_value: float | None,
             tex: float, texture_group: str | None, chill_ok: bool, irrigated: bool) -> tuple[list[str], list[str]]:
    good, problems = [], []
    mean = lambda attr: float(np.mean([getattr(s, attr) for s in seasons]))  # noqa: E731
    season_temp, season_rain, stored = mean("mean_temp"), mean("rain"), mean("stored")
    frost_nights = mean("frost_nights")
    if frost_nights >= 2:
        problems.append(f"frost risk: about {frost_nights:.0f} nights below {crop.ktmp:g}°C in its season")
    if temp < 0.5:
        if season_temp < crop.topmn:
            problems.append(f"too cold now (about {season_temp:.0f}°C; it likes {crop.topmn:g}-{crop.topmx:g}°C)")
        elif season_temp > crop.topmx or mean("hot_share") > 0.5:
            problems.append(f"too hot now (about {season_temp:.0f}°C; it likes {crop.topmn:g}-{crop.topmx:g}°C)")
        elif frost_nights < 2:
            problems.append("temperatures are only borderline for it")
    elif temp >= 0.75:
        good.append(f"good temperatures (about {season_temp:.0f}°C)")

    water = season_rain + stored
    if rain < 0.5 and water < crop.ropmn:
        problems.append(f"too little rain: about {season_rain:.0f} mm in its season, "
                        f"it needs {crop.ropmn:g} mm or more")
    elif rain < 0.5:
        problems.append(f"too much rain: about {season_rain:.0f} mm in its season, "
                        f"it does best under {crop.ropmx:g} mm")
    elif irrigated and water < crop.ropmn:
        need = mean("irrigation")
        good.append(f"fine if you water it (about {need:.0f} mm of watering over the season)" if need >= 20 else
                    "rain and soil moisture should cover most of its water; water if the soil dries out")
    elif rain >= 0.75:
        good.append(f"rain fits (about {season_rain:.0f} mm in its season)")

    if ph_value is not None:
        if ph < 0.9:
            side = "acidic" if ph_value < crop.phopmn else "alkaline"
            strength = "too" if ph <= PH_OUTSIDE else "a bit"
            problems.append(f"soil is {strength} {side} for it "
                            f"(pH {ph_value:.1f}; it likes {crop.phopmn:g}-{crop.phopmx:g})")
        else:
            good.append(f"soil pH {ph_value:.1f} suits it")
    if tex < 1 and texture_group:
        prefers = " or ".join(sorted(crop.texture_best - {"organic", "wide"})) or "a different"
        problems.append(f"prefers {prefers} soil (yours is {texture_group})")
    if not chill_ok:
        problems.append("needs cold winters to flower and fruit")
    return good, problems


def score_crop(crop: Crop, climate: Climate, start: date, soil: Soil | None, irrigated: bool,
               explain: bool = True) -> CropScore | None:
    """Score one crop for planting on `start`. None if the history is too short to judge."""
    starts = climate.past_starts(start, 365 if crop.perennial else crop.gmax)
    if not starts:
        return None
    texture_group = soil.texture_group if soil else None
    ph_value = soil.ph if soil else None
    seasons = [_season(crop, climate, i, irrigated, texture_group) for i in starts]
    ph, tex = ph_factor(crop, ph_value), texture_factor(crop, texture_group)
    chill_ok = not crop.needs_chill or climate.coldest_month_tmin < CHILL_TMIN
    finals = [min(s.temp, s.rain_score) * ph * tex * (1.0 if chill_ok else 0.1) for s in seasons]

    mean = lambda attr: float(np.mean([getattr(s, attr) for s in seasons]))  # noqa: E731
    temp, rain = mean("temp"), mean("rain_score")
    good, problems = ([], [])
    if explain:
        good, problems = _explain(crop, seasons, temp, rain, ph, ph_value, tex, texture_group, chill_ok, irrigated)
    return CropScore(
        crop=crop, score=round(float(np.mean(finals)), 3), temp=temp, rain=rain, ph=ph, texture=tex,
        season_days=int(round(mean("days"))), season_temp=mean("mean_temp"), season_rain=mean("rain"),
        water_use=mean("water_use"), irrigation=mean("irrigation"), good=good, problems=problems, years=len(seasons),
    )


def month_starts(today: date, months: int = 12) -> list[date]:
    """The 1st of each of the next `months` months (starting next month)."""
    out, y, m = [], today.year, today.month
    for _ in range(months):
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        out.append(date(y, m, 1))
    return out


def rank_crops(crops: list[Crop], history: pd.DataFrame, today: date, soil: Soil | None,
               irrigated: bool, by_month: bool = True) -> list[CropScore]:
    """All crops scored for planting today, best first (ties: less watering first).

    With by_month, each result also carries its score for planting in each of the coming 12 months.
    """
    climate = Climate(history)
    results = []
    for crop in crops:
        now = score_crop(crop, climate, today, soil, irrigated)
        if now is None:
            continue
        if by_month and not crop.perennial:
            monthly = []
            for start in month_starts(today):
                later = score_crop(crop, climate, start, soil, irrigated, explain=False)
                if later is not None:
                    monthly.append((start, later.score))
            now = replace(now, monthly=tuple(monthly))
        results.append(now)
    results.sort(key=lambda r: (-r.score, r.irrigation, r.crop.name))
    return results


def best_planting_month(rainfed: list[CropScore], top: int = 5) -> tuple[date, list[tuple[Crop, float]]] | None:
    """The coming month when the most annual crops do well on rain alone, with its best crops."""
    by_month: dict[date, list[tuple[Crop, float]]] = {}
    for r in rainfed:
        for start, score in r.monthly:
            by_month.setdefault(start, []).append((r.crop, score))
    if not by_month:
        return None
    ranked = {m: sorted(v, key=lambda cs: -cs[1])[:top] for m, v in by_month.items()}
    month = max(ranked, key=lambda m: (round(np.mean([s for _, s in ranked[m]]), 2), -m.toordinal()))
    best = [(c, s) for c, s in ranked[month] if s >= 0.4]
    return (month, best) if best else None


def describe_score(score: float) -> str:
    if score >= 0.8:
        return "Very good"
    if score >= 0.6:
        return "Good"
    if score >= 0.4:
        return "Possible"
    if score >= 0.2:
        return "Poor"
    return "Not suitable"


def months_label(start: date, days: int) -> str:
    """'Nov to Feb' for a season starting `start` and lasting `days`."""
    if days >= 330:
        return "all year"
    end = pd.Timestamp(start) + pd.Timedelta(days=max(days - 1, 0))
    return f"{start:%b} to {end:%b}"
