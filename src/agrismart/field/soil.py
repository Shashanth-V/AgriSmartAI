"""Soil at the field, without a soil test: ISRIC SoilGrids (global 250 m soil maps), or the farmer's soil type.

SoilGrids gives pH, sand/silt/clay, organic carbon, total nitrogen and CEC for the top
30 cm. It does not give phosphorus or potassium; only a soil test can. It leaves out
towns and water, so when the exact point has no data we try nearby points.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

from agrismart.config import SOIL_NEARBY_KM
from agrismart.field.http import ServiceError, get_json
from agrismart.logging_setup import get_logger

log = get_logger(__name__)

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
PROPERTIES = ["phh2o", "clay", "sand", "silt", "soc", "nitrogen", "cec"]
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}   # label -> thickness, for a weighted average
# SoilGrids stores whole numbers; divide to get: pH, % (from g/kg), % organic carbon (from dg/kg),
# g/kg nitrogen (from cg/kg), cmol(c)/kg (from mmol(c)/kg).
DIVISORS = {"phh2o": 10, "clay": 10, "sand": 10, "silt": 10, "soc": 100, "nitrogen": 100, "cec": 10}


@dataclass(frozen=True)
class Soil:
    source: str
    ph: float | None = None
    clay: float | None = None             # %
    sand: float | None = None             # %
    silt: float | None = None             # %
    organic_carbon: float | None = None   # %
    nitrogen: float | None = None         # g/kg, total nitrogen
    cec: float | None = None              # cmol(c)/kg
    texture_group: str | None = None      # "heavy", "medium" or "light" (EcoCrop's soil groups)
    distance_km: float = 0.0              # > 0 when a nearby point was used

    @property
    def texture(self) -> str | None:
        if None in (self.sand, self.silt, self.clay):
            return None
        return texture_class(self.sand, self.silt, self.clay)

    @property
    def ph_label(self) -> str:
        return ph_label(self.ph)

    @property
    def fertility_label(self) -> str:
        """Organic carbon classes used on India's Soil Health Card: <0.5% low, 0.5-0.75% medium, >0.75% high."""
        oc = self.organic_carbon
        if oc is None:
            return "unknown"
        return "low" if oc < 0.5 else "medium" if oc <= 0.75 else "high"


def ph_label(ph: float | None) -> str:
    if ph is None:
        return "unknown"
    if ph < 5.5:
        return "strongly acidic"
    if ph < 6.5:
        return "slightly acidic"
    if ph <= 7.5:
        return "neutral"
    if ph <= 8.5:
        return "alkaline"
    return "strongly alkaline"


def texture_class(sand: float, silt: float, clay: float) -> str:
    """USDA soil texture triangle."""
    total = sand + silt + clay
    if total <= 0:
        return "unknown"
    sand, silt, clay = (100 * v / total for v in (sand, silt, clay))
    if silt + 1.5 * clay < 15:
        return "sand"
    if silt + 2 * clay < 30:
        return "loamy sand"
    if (7 <= clay < 20 and sand > 52) or (clay < 7 and silt < 50):
        return "sandy loam"
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52:
        return "loam"
    if silt >= 80 and clay < 12:
        return "silt"
    if silt >= 50 and clay < 27:
        return "silt loam"
    if 20 <= clay < 35 and silt < 28 and sand > 45:
        return "sandy clay loam"
    if 27 <= clay < 40 and sand <= 20:
        return "silty clay loam"
    if 27 <= clay < 40 and sand <= 45:
        return "clay loam"
    if clay >= 35 and sand > 45:
        return "sandy clay"
    if clay >= 40 and silt >= 40:
        return "silty clay"
    return "clay"


TEXTURE_GROUPS = {
    "sand": "light", "loamy sand": "light", "sandy loam": "light",
    "loam": "medium", "silt loam": "medium", "silt": "medium", "sandy clay loam": "medium",
    "clay loam": "medium", "silty clay loam": "medium",
    "sandy clay": "heavy", "silty clay": "heavy", "clay": "heavy",
}
TEXTURE_WORDS = {"light": "sandy, drains fast", "medium": "loamy, holds water well",
                 "heavy": "clayey, holds water long"}


@dataclass(frozen=True)
class SoilType:
    name: str
    ph: float
    texture_group: str
    hint: str


# Typical values for common soil types (India), for farmers who know their soil by name.
SOIL_TYPES = [
    SoilType("Black soil (regur, cotton soil)", 7.8, "heavy", "dark, sticky when wet, cracks when dry"),
    SoilType("Red soil", 6.3, "medium", "reddish, crumbly, low in nutrients"),
    SoilType("Alluvial soil (river plains)", 7.2, "medium", "soft, fertile soil along rivers"),
    SoilType("Laterite soil", 5.5, "light", "red-brown, hard when dry, acidic"),
    SoilType("Sandy or desert soil", 8.0, "light", "loose sand, dries out quickly"),
    SoilType("Hill or forest soil", 5.8, "medium", "dark top layer, rich in leaf litter"),
    SoilType("Clay soil", 7.0, "heavy", "smooth, stays wet and sticky"),
    SoilType("Salty or alkaline soil (usar)", 9.0, "heavy", "white crust on top, poor growth"),
]


def soil_from_type(soil_type: SoilType) -> Soil:
    return Soil(source=f"Your choice: {soil_type.name} (typical values)", ph=soil_type.ph,
                texture_group=soil_type.texture_group)


def _query(lat: float, lon: float) -> Soil | None:
    params = [("lon", round(lon, 5)), ("lat", round(lat, 5)), ("value", "mean")]
    params += [("property", p) for p in PROPERTIES] + [("depth", d) for d in DEPTHS]
    data = get_json(SOILGRIDS_URL, params, service="soil map service (SoilGrids)", timeout=45)
    values = {}
    for layer in data.get("properties", {}).get("layers", []):
        name = layer.get("name")
        total = weight = 0.0
        for depth in layer.get("depths", []):
            v = (depth.get("values") or {}).get("mean")
            w = DEPTHS.get(depth.get("label"), 0)
            if v is not None and w:
                total, weight = total + v * w, weight + w
        if name in DIVISORS and weight:
            values[name] = round(total / weight / DIVISORS[name], 2)
    if "phh2o" not in values and "clay" not in values:
        return None
    soil = Soil(source="SoilGrids soil map (ISRIC, 250 m)", ph=values.get("phh2o"), clay=values.get("clay"),
                sand=values.get("sand"), silt=values.get("silt"), organic_carbon=values.get("soc"),
                nitrogen=values.get("nitrogen"), cec=values.get("cec"))
    return replace(soil, texture_group=TEXTURE_GROUPS.get(soil.texture or ""))


def _offset(lat: float, lon: float, km: float, bearing_deg: float) -> tuple[float, float]:
    dlat = km / 111.0 * math.cos(math.radians(bearing_deg))
    dlon = km / (111.0 * max(math.cos(math.radians(lat)), 0.1)) * math.sin(math.radians(bearing_deg))
    return lat + dlat, lon + dlon


def get_soil(lat: float, lon: float, nearby_km: float = SOIL_NEARBY_KM, pause_s: float = 1.0) -> Soil | None:
    """Soil at the point, else at the nearest of 4 points nearby_km away. None if the map has no data here.

    Raises ServiceError if the service can't be reached at all. SoilGrids allows about 5 requests
    a minute, so nearby points are tried one at a time and we stop at the first with data.
    """
    soil = _query(lat, lon)
    if soil is not None:
        return soil
    for bearing in (90, 270, 0, 180):
        time.sleep(pause_s)
        try:
            soil = _query(*_offset(lat, lon, nearby_km, bearing))
        except ServiceError as e:
            log.warning("Nearby soil lookup stopped: %s", e)
            return None
        if soil is not None:
            return replace(soil, distance_km=nearby_km)
    return None
