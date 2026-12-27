import pytest
from PIL import Image

from agrismart.disease.images import ImageRejected, load_upload, to_model_input
from conftest import to_bytes


@pytest.mark.parametrize("name,data,reason", [
    ("photo.heic", b"anything", "HEIC"),
    ("doc.pdf", b"%PDF-1.4", "PDF"),
    ("anim.gif", b"GIF89a", "GIF"),
    ("empty.jpg", b"", "empty"),
    ("fake.jpg", b"this is not an image", "couldn't be opened"),
])
def test_rejects_unusable_files(name, data, reason):
    with pytest.raises(ImageRejected, match=reason):
        load_upload(name, data)


def test_rejects_truncated_jpeg(leaf_path):
    data = leaf_path.read_bytes()
    with pytest.raises(ImageRejected, match="couldn't be opened"):
        load_upload("cut.jpg", data[: len(data) // 3])


def test_rejects_tiny_long_and_flat_images(leaf_image):
    with pytest.raises(ImageRejected, match="too small"):
        load_upload("tiny.png", to_bytes(leaf_image.resize((50, 50))))
    with pytest.raises(ImageRejected, match="long and thin"):
        load_upload("strip.png", to_bytes(Image.new("RGB", (3000, 300), "white")))
    with pytest.raises(ImageRejected, match="flat colour"):
        load_upload("green.png", to_bytes(Image.new("RGB", (800, 800), (34, 139, 34))))


def test_rejects_oversized_file(monkeypatch, leaf_image):
    monkeypatch.setattr("agrismart.disease.images.MAX_UPLOAD_MB", 0.001)
    with pytest.raises(ImageRejected, match="larger than"):
        load_upload("big.png", to_bytes(leaf_image))


@pytest.mark.parametrize("mode,fmt,name", [("CMYK", "JPEG", "a.jpg"), ("RGBA", "PNG", "a.png"),
                                           ("RGB", "WEBP", "a.webp"), ("RGB", "PNG", "png_named.jpg")])
def test_accepts_awkward_but_valid_images(leaf_image, mode, fmt, name):
    img = load_upload(name, to_bytes(leaf_image.convert(mode), fmt))
    assert img.mode == "RGB"


def test_model_input_shape(leaf_image):
    batch = to_model_input(leaf_image.resize((400, 250)))
    assert batch.shape == (1, 224, 224, 3)
    assert batch.max() > 1  # model does its own scaling
