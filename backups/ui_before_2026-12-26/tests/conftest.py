import io

import pytest
from PIL import Image, ImageDraw

from agrismart.config import PLANTVILLAGE_DIR


def to_bytes(img: Image.Image, fmt: str = "PNG", **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


@pytest.fixture(scope="session")
def leaf_path():
    path = next((PLANTVILLAGE_DIR / "Tomato___Late_blight").glob("*"), None)
    if path is None:
        pytest.skip("PlantVillage images not downloaded")
    return path


@pytest.fixture(scope="session")
def leaf_image(leaf_path):
    return Image.open(leaf_path).convert("RGB")


@pytest.fixture(scope="session")
def table_screenshot():
    """A screenshot of a text table: the kind of image that used to get a disease diagnosis."""
    img = Image.new("RGB", (1200, 700), "white")
    draw = ImageDraw.Draw(img)
    for row in range(14):
        y = 20 + row * 48
        draw.line([(20, y), (1180, y)], fill=(180, 180, 180))
        for col in range(5):
            draw.text((40 + col * 230, y + 15), f"Cell {row}-{col} value 0.{row}{col}", fill="black")
    return img


def make_history(start="2019-11-01", end="2026-10-31", mean_c=25.0, swing_c=5.0, rain_mm_per_year=1200.0,
                 wet_months=(6, 7, 8, 9), min_gap_c=6.0, et0=4.0):
    """Synthetic daily weather: a yearly temperature wave, rain falling only in `wet_months`."""
    import numpy as np
    import pandas as pd

    days = pd.date_range(start, end, freq="D")
    doy = days.dayofyear.to_numpy()
    tmean = mean_c + swing_c * np.sin(2 * np.pi * (doy - 105) / 365)   # warmest in late July
    wet = np.isin(days.month, wet_months)
    rain = np.where(wet, rain_mm_per_year / max(wet.sum() / (len(days) / 365), 1), 0.0)
    return pd.DataFrame({"tmean": tmean, "tmin": tmean - min_gap_c, "tmax": tmean + min_gap_c, "rain": rain,
                         "humidity": np.where(wet, 85.0, 55.0), "et0": et0}, index=days)


@pytest.fixture
def history_factory():
    return make_history
