"""Where is the field? From a photo's GPS tags, typed coordinates, or a place-name search."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from PIL import Image

from agrismart.field.http import get_json

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
GPS_IFD = 0x8825


@dataclass(frozen=True)
class Location:
    lat: float
    lon: float
    source: str          # "photo", "device", "search" or "typed"
    label: str = ""      # place name, if known

    @property
    def coords(self) -> str:
        ns, ew = ("N" if self.lat >= 0 else "S"), ("E" if self.lon >= 0 else "W")
        return f"{abs(self.lat):.4f}°{ns}, {abs(self.lon):.4f}°{ew}"


def valid_coordinates(lat: float, lon: float) -> bool:
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    if lat != lat or lon != lon:  # NaN
        return False
    return -90 <= lat <= 90 and -180 <= lon <= 180 and not (abs(lat) < 1e-6 and abs(lon) < 1e-6)


def _to_degrees(value) -> float | None:
    """EXIF stores degrees, minutes, seconds as three fractions."""
    try:
        d, m, s = (float(v) for v in value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return d + m / 60 + s / 3600


def _ref(value) -> str:
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    return str(value or "").strip().upper()[:1]


def gps_from_photo(data: bytes) -> tuple[float, float] | None:
    """(lat, lon) from the photo's EXIF GPS tags, or None if the photo has no usable location."""
    try:
        gps = Image.open(io.BytesIO(data)).getexif().get_ifd(GPS_IFD)
    except Exception:
        return None
    if not gps:
        return None
    lat, lon = _to_degrees(gps.get(2)), _to_degrees(gps.get(4))
    if lat is None or lon is None:
        return None
    if _ref(gps.get(1)) == "S":
        lat = -lat
    if _ref(gps.get(3)) == "W":
        lon = -lon
    return (round(lat, 6), round(lon, 6)) if valid_coordinates(lat, lon) else None


_NUMBER = r"([-+]?\d+(?:\.\d+)?)\s*°?\s*([NSEW])?"


def parse_coordinates(text: str) -> tuple[float, float] | None:
    """Read '12.52, 76.90', '12.52 76.90' or '12.52N 76.90E'. Returns None if it isn't a valid pair."""
    found = re.findall(_NUMBER, (text or "").upper())
    if len(found) != 2:
        return None
    (lat, lat_ref), (lon, lon_ref) = found
    if lat_ref in {"E", "W"} or lon_ref in {"N", "S"}:  # written as longitude first
        (lat, lat_ref), (lon, lon_ref) = (lon, lon_ref), (lat, lat_ref)
    lat, lon = float(lat), float(lon)
    lat = -abs(lat) if lat_ref == "S" else lat
    lon = -abs(lon) if lon_ref == "W" else lon
    return (lat, lon) if valid_coordinates(lat, lon) else None


@dataclass(frozen=True)
class Place:
    name: str
    lat: float
    lon: float

    def to_location(self) -> Location:
        return Location(self.lat, self.lon, "search", self.name)


def search_places(query: str, count: int = 6) -> list[Place]:
    """Villages, towns and cities matching the name (Open-Meteo geocoding, from GeoNames)."""
    query = (query or "").strip()
    if len(query) < 2:
        return []
    data = get_json(GEOCODE_URL, {"name": query, "count": count, "language": "en", "format": "json"},
                    service="place search")
    places = []
    for r in data.get("results") or []:
        parts = [r.get("name"), r.get("admin2"), r.get("admin1"), r.get("country")]
        name = ", ".join(dict.fromkeys(p for p in parts if p))  # drop repeats like "Mandya, Mandya"
        if valid_coordinates(r.get("latitude"), r.get("longitude")):
            places.append(Place(name, float(r["latitude"]), float(r["longitude"])))
    return places


def place_name(lat: float, lon: float) -> str:
    """A short 'village, district, state' name for the point (OpenStreetMap Nominatim), or ''."""
    data = get_json(REVERSE_URL, {"format": "jsonv2", "lat": lat, "lon": lon, "zoom": 14, "accept-language": "en"},
                    service="map service", timeout=10)
    a = data.get("address") or {}
    local = next((a[k] for k in ("village", "hamlet", "town", "suburb", "city", "municipality") if a.get(k)), None)
    district = a.get("state_district") or a.get("county")
    parts = [local, district, a.get("state"), a.get("country")]
    return ", ".join(dict.fromkeys(p for p in parts if p))
