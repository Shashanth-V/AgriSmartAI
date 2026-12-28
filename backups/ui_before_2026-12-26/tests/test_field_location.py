import io

import pytest
from PIL import ExifTags, Image
from PIL.TiffImagePlugin import IFDRational

from agrismart.field.location import Location, gps_from_photo, parse_coordinates, valid_coordinates


def photo_with_gps(lat_ref="N", lat=(12, 31, 12), lon_ref="E", lon=(76, 54, 0)) -> bytes:
    img = Image.new("RGB", (300, 200), (40, 120, 40))
    exif = Image.Exif()
    exif[ExifTags.IFD.GPSInfo] = {
        ExifTags.GPS.GPSLatitudeRef: lat_ref, ExifTags.GPS.GPSLatitude: tuple(IFDRational(v) for v in lat),
        ExifTags.GPS.GPSLongitudeRef: lon_ref, ExifTags.GPS.GPSLongitude: tuple(IFDRational(v) for v in lon),
    }
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def test_reads_gps_from_photo():
    lat, lon = gps_from_photo(photo_with_gps())
    assert lat == pytest.approx(12.52, abs=1e-4) and lon == pytest.approx(76.9, abs=1e-4)


def test_southern_and_western_hemispheres():
    lat, lon = gps_from_photo(photo_with_gps("S", (33, 52, 0), "W", (70, 40, 0)))
    assert lat < 0 and lon < 0


@pytest.mark.parametrize("data", [b"", b"not an image", None])
def test_photo_without_gps(data, leaf_path):
    assert gps_from_photo(leaf_path.read_bytes() if data is None else data) is None


def test_zero_zero_is_not_a_location():
    assert gps_from_photo(photo_with_gps(lat=(0, 0, 0), lon=(0, 0, 0))) is None


@pytest.mark.parametrize("text,expected", [
    ("12.52, 76.90", (12.52, 76.90)),
    ("12.52 76.90", (12.52, 76.90)),
    ("12.52N 76.90E", (12.52, 76.90)),
    ("76.90E, 12.52N", (12.52, 76.90)),
    ("33.9S 18.4E", (-33.9, 18.4)),
])
def test_parse_coordinates(text, expected):
    assert parse_coordinates(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "Mandya", "12.5", "95, 10", "10, 200", "1 2 3"])
def test_parse_coordinates_rejects_nonsense(text):
    assert parse_coordinates(text) is None


def test_valid_coordinates():
    assert valid_coordinates(12.5, 76.9)
    assert not valid_coordinates(float("nan"), 1)
    assert not valid_coordinates("abc", 1)
    assert not valid_coordinates(0, 0)


def test_location_label():
    assert Location(12.5, -76.9, "typed").coords == "12.5000°N, 76.9000°W"
