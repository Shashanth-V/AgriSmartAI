"""How much to water this week: a simple FAO-56 soil water balance on the 7-day forecast.

Each day the crop uses Kc x ET0 mm of water (ET0 is the forecast evaporation from a reference
grass field; Kc depends on the crop and its growth stage). Rain refills the soil. When the
soil has lost more than it can spare without stressing the plants (less for sandy soil, more
for clay), it is time to water, unless good rain is expected in the next day or two. How dry
the soil is today comes from the farmer (when it was last soaked) or the last two weeks' weather.
1 mm of water = 1 litre per square metre = about 4,047 litres per acre.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from agrismart.field.suitability import PADDY_SEEPAGE_MM_DAY, Crop, effective_rain
from agrismart.field.weather import Forecast

ACRE_M2 = 4046.86
STAGES = {
    "Just sown or young seedlings": "ini",
    "Growing fast (new leaves and stems)": "dev",
    "Flowering or fruiting": "mid",
    "Ripening, close to harvest": "end",
}
# Water the root zone can lose before plants feel stress (FAO-56 "readily available water", shallow roots).
READILY_AVAILABLE_MM = {"light": 20, "medium": 35, "heavy": 50, None: 30}
RAIN_LIKELY = 60   # % chance of rain treated as "expected"
SOAKING_RAIN_MM = 10   # effective rain that wets the root zone through
LAST_SOAKED = {    # farmer's answer -> days ago (None: work it out from the weather)
    "Don't know (use the recent weather)": None,
    "Today or yesterday": 1,
    "2-4 days ago": 3,
    "5-7 days ago": 6,
    "More than a week ago": 14,
}
HOT_DAY_C = 35


def stage_kc(crop: Crop, stage: str) -> float:
    key = STAGES.get(stage, stage)
    if crop.perennial:
        return crop.kc_mid
    return {"ini": crop.kc_ini, "dev": (crop.kc_ini + crop.kc_mid) / 2, "mid": crop.kc_mid,
            "end": crop.kc_end}.get(key, crop.kc_mid)


@dataclass(frozen=True)
class WaterDay:
    day: date
    rain: float
    rain_chance: float
    crop_use: float      # mm the crop uses that day
    water_mm: float      # mm to apply that day (0 = no watering)
    note: str

    @property
    def litres_per_acre(self) -> float:
        return self.water_mm * ACRE_M2


@dataclass(frozen=True)
class WaterPlan:
    crop: Crop
    stage: str
    kc: float
    crop_use: float          # mm used over the week
    rain: float              # mm forecast
    effective_rain: float    # mm of that rain that reaches the roots
    water_mm: float          # mm of watering for the week
    days: list[WaterDay]
    tips: list[str] = field(default_factory=list)

    @property
    def litres_per_acre(self) -> float:
        return self.water_mm * ACRE_M2

    @property
    def waterings(self) -> int:
        return sum(d.water_mm > 0 for d in self.days)


def soil_dryness_now(forecast: Forecast, kc: float, spare: float, last_soaked_days_ago: int | None) -> float:
    """mm of water the root zone has lost since it was last soaked.

    If the farmer says when the field was last soaked (good rain or watering), start from that day.
    Otherwise use the weather: start from the last day of good rain in the past fortnight, or, if it
    hasn't rained properly, assume the soil is already dry enough to need water.
    """
    past = forecast.past
    if last_soaked_days_ago is not None:
        start = max(len(past) - last_soaked_days_ago, 0)
    else:
        soaked = [i for i, d in enumerate(past) if float(effective_rain(d.rain)) >= SOAKING_RAIN_MM]
        if not soaked:
            return spare
        start = soaked[-1] + 1
    dry = 0.0
    for d in past[start:]:
        dry = min(max(0.0, dry + kc * d.et0 - float(effective_rain(d.rain))), 2 * spare)
    return dry


def weekly_plan(forecast: Forecast, crop: Crop, stage: str, texture_group: str | None,
                last_soaked_days_ago: int | None = None) -> WaterPlan:
    kc = stage_kc(crop, stage)
    spare = READILY_AVAILABLE_MM.get(texture_group, READILY_AVAILABLE_MM[None])
    dry = soil_dryness_now(forecast, kc, spare, last_soaked_days_ago)

    days, upcoming = [], forecast.days
    for i, d in enumerate(upcoming):
        use, eff = kc * d.et0, float(effective_rain(d.rain))
        likely = [n for n in upcoming[i + 1:i + 3] if n.rain_chance >= RAIN_LIKELY]
        rain_soon = sum(float(effective_rain(n.rain)) for n in likely)
        if crop.paddy:
            need = max(0.0, use + PADDY_SEEPAGE_MM_DAY - eff)
            water, note = (0.0, "Rain keeps the water level up") if need == 0 else (need, "Top up the standing water")
        else:
            dry = max(0.0, dry + use - eff)
            if dry < spare:
                water = 0.0
                note = "Rain today, no watering" if eff >= use and d.rain >= 2 else "No watering needed"
            elif rain_soon >= 0.7 * dry:
                water, note = 0.0, f"Wait: rain expected {likely[0].date:%a}"
            else:
                water, dry = dry, 0.0
                note = "Water today"
        days.append(WaterDay(d.date, d.rain, d.rain_chance, round(use, 1), round(water, 1), note))

    rain = sum(d.rain for d in upcoming)
    plan = WaterPlan(crop, stage, kc, round(sum(d.crop_use for d in days), 1), round(rain, 1),
                     round(float(effective_rain([d.rain for d in upcoming]).sum()), 1),
                     round(sum(d.water_mm for d in days), 1), days)
    return WaterPlan(**{**plan.__dict__, "tips": _tips(plan, forecast, texture_group, STAGES.get(stage, stage))})


def _tips(plan: WaterPlan, forecast: Forecast, texture_group: str | None, stage: str) -> list[str]:
    tips = []
    if plan.crop.paddy:
        tips.append("Keep 2-5 cm of water standing in the field; drain it about 2 weeks before harvest.")
    elif texture_group == "light":
        tips.append("Sandy soil holds little water: water a little, more often, and mulch to slow drying.")
    elif texture_group == "heavy":
        tips.append("Clay soil holds water long: water deeply but less often, and don't let water stand.")
    if any(d.t_max >= HOT_DAY_C for d in forecast.days):
        tips.append("Hot days ahead: water early in the morning or in the evening, not at midday.")
    if any(d.rain >= 30 for d in forecast.days):
        tips.append("Heavy rain is forecast: clear drainage channels so water doesn't stand around the roots.")
    if stage == "end" and not plan.crop.perennial:
        tips.append("The crop is ripening: water less from now on, unless the soil gets very dry.")
    if plan.water_mm == 0 and not plan.crop.paddy:
        tips.append("No watering is needed this week if the forecast holds. Check the soil by hand: water if it "
                    "is dry 5 cm down.")
    return tips
