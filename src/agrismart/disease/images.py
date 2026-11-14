"""Validate uploaded files and prepare them for the disease model.

Every check returns a plain-language reason so careless uploads (screenshots of
the wrong thing, iPhone HEIC, PDFs, renamed files, tiny or broken images) never
reach the model or crash the app.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from agrismart.config import IMAGE_SIZE, MAX_ASPECT_RATIO, MAX_IMAGE_PIXELS, MAX_UPLOAD_MB, MIN_IMAGE_SIDE_PX

READABLE_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP", "TIFF"}
# Extensions the uploader accepts. HEIC/GIF/PDF are accepted only so we can explain why they don't work.
UPLOAD_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "heic", "heif", "gif", "pdf"]


class ImageRejected(ValueError):
    """The upload can't be used. str(error) is a message safe to show users."""


def load_upload(filename: str, data: bytes) -> Image.Image:
    """Return an RGB, upright PIL image, or raise ImageRejected."""
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext in {"heic", "heif"}:
        raise ImageRejected("iPhone HEIC photos aren't supported. Save the photo as JPG first "
                            "(on the iPhone: Settings > Camera > Formats > Most Compatible), then upload it again.")
    if ext == "pdf":
        raise ImageRejected("That's a PDF, not a photo. Upload a JPG or PNG photo of a leaf.")
    if ext == "gif":
        raise ImageRejected("GIF files aren't supported. Upload a JPG or PNG photo of a leaf.")
    if not data:
        raise ImageRejected("That file is empty. Upload a JPG or PNG photo of a leaf.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageRejected(f"That file is larger than {MAX_UPLOAD_MB} MB. Upload a smaller photo.")

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        Image.open(io.BytesIO(data)).verify()
        img = Image.open(io.BytesIO(data))
        if img.format not in READABLE_FORMATS:
            raise ImageRejected("That file type isn't supported. Upload a JPG or PNG photo of a leaf.")
        if getattr(img, "n_frames", 1) > 1 and img.format not in {"MPO", "TIFF"}:
            raise ImageRejected("Animated images aren't supported. Upload a normal photo of a leaf.")
        img = ImageOps.exif_transpose(img).convert("RGB")
    except ImageRejected:
        raise
    except Image.DecompressionBombError:
        raise ImageRejected("That image is far too large in pixels. Upload a normal phone or camera photo.") from None
    except Exception:
        raise ImageRejected("That file couldn't be opened as an image. It may be damaged or not really a photo. "
                            "Try another JPG or PNG.") from None

    w, h = img.size
    if min(w, h) < MIN_IMAGE_SIDE_PX:
        raise ImageRejected(f"That image is too small ({w}x{h} pixels). "
                            f"Upload a photo at least {MIN_IMAGE_SIDE_PX} pixels on each side.")
    if max(w, h) / min(w, h) > MAX_ASPECT_RATIO:
        raise ImageRejected("That image is very long and thin. Crop it so the leaf fills most of the picture.")
    if np.asarray(img.resize((64, 64)), dtype=np.float32).reshape(-1, 3).std(axis=0).max() < 6:  # per channel
        raise ImageRejected("That image is almost a single flat colour. Upload a real photo of a leaf.")
    return img


def to_model_input(img: Image.Image) -> np.ndarray:
    """Centre-crop to a square (the model was trained on square photos), resize, add a batch axis.

    Pixel values stay 0..255: the model applies MobileNetV2 preprocessing itself.
    """
    square = ImageOps.fit(img.convert("RGB"), IMAGE_SIZE)
    return np.expand_dims(np.asarray(square, dtype="float32"), 0)


def load_training_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize(IMAGE_SIZE), dtype="float32")
