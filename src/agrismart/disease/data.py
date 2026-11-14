"""Download the image datasets used to train the disease model and the plant check.

Sources (images land under data/raw/, already-downloaded files are skipped):

- PlantVillage (github.com/spMohanty/PlantVillage-Dataset, raw/color): 38 classes of
  healthy and diseased leaves from 14 plants, photographed on plain backgrounds.
- PlantDoc (github.com/pratikkayal/PlantDoc-Dataset, CC BY 4.0): about 2,600 photos taken
  in fields and gardens with busy backgrounds. Its 28 classes are mapped onto the
  PlantVillage class names, so the model learns to cope with real-world photos.
- Plant-check images: Imagenette (a 10-class subset of ImageNet, for research use) as
  "not a plant", and the TensorFlow flower photos (CC BY) as "a plant, but not a leaf
  the model knows". They only train the "is this a plant?" check.

Run: python -m agrismart.disease.data [--per-class 400]   (or scripts/download_data.py)
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from agrismart.config import PLANT_CHECK_DIR, PLANTDOC_DIR, PLANTVILLAGE_DIR, RAW_DATA_DIR
from agrismart.logging_setup import get_logger

log = get_logger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
USER_AGENT = "AgriSmartAI-dataset-downloader"

PV_REPO = "spMohanty/PlantVillage-Dataset"
PV_RAW = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/"
PD_REPO = "pratikkayal/PlantDoc-Dataset"
PD_RAW = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/"

# PlantDoc folder name -> PlantVillage class name
PLANTDOC_TO_PLANTVILLAGE = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
FLOWERS_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _tree(repo: str, sha: str, recursive: bool = False) -> dict:
    suffix = "?recursive=1" if recursive else ""
    return _get_json(f"https://api.github.com/repos/{repo}/git/trees/{sha}{suffix}")


def _subtree_sha(repo: str, parent_sha: str, name: str) -> str:
    return next(e["sha"] for e in _tree(repo, parent_sha)["tree"] if e["path"] == name)


def _fetch(url: str, dest: Path, max_side: int | None = None) -> bool:
    """Download one image. With max_side, re-save it as a JPEG no larger than that (saves disk space)."""
    if dest.exists():
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if max_side is None:
            dest.write_bytes(data)
        else:
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.thumbnail((max_side, max_side))
            img.save(dest, "JPEG", quality=90)
        return True
    except Exception as e:  # one broken file shouldn't stop the whole download
        log.warning("Skipped %s (%s)", url, e)
        return False


def _run(jobs: list[tuple], label: str) -> int:
    with ThreadPoolExecutor(max_workers=16) as pool:
        ok = sum(pool.map(lambda job: _fetch(*job), jobs))
    log.info("%s: %d of %d images ready", label, ok, len(jobs))
    return ok


def download_plantvillage(per_class: int = 400, out_dir: Path = PLANTVILLAGE_DIR) -> int:
    root = _get_json(f"https://api.github.com/repos/{PV_REPO}/commits/master")["commit"]["tree"]["sha"]
    color_sha = _subtree_sha(PV_REPO, _subtree_sha(PV_REPO, root, "raw"), "color")
    classes = {e["path"]: e["sha"] for e in _tree(PV_REPO, color_sha)["tree"] if e["type"] == "tree"}

    # One recursive call lists most files; GitHub truncates it, so fetch the rest class by class.
    full = _tree(PV_REPO, color_sha, recursive=True)
    files: dict[str, list[str]] = defaultdict(list)
    for e in full["tree"]:
        if e["type"] == "blob" and e["path"].lower().endswith(IMAGE_SUFFIXES):
            cls, name = e["path"].split("/", 1)
            files[cls].append(name)
    incomplete = {cls for cls in classes if cls not in files}
    if full.get("truncated") and files:
        incomplete.add(full["tree"][-1]["path"].split("/", 1)[0])  # the last class may be cut short
    for cls in incomplete:
        files[cls] = [e["path"] for e in _tree(PV_REPO, classes[cls])["tree"]
                      if e["type"] == "blob" and e["path"].lower().endswith(IMAGE_SUFFIXES)]

    jobs = []
    for cls in sorted(classes):
        (out_dir / cls).mkdir(parents=True, exist_ok=True)
        for name in sorted(files[cls])[:per_class]:
            jobs.append((PV_RAW + urllib.parse.quote(f"{cls}/{name}"), out_dir / cls / name))
    log.info("PlantVillage: %d classes, %d images queued", len(classes), len(jobs))
    return _run(jobs, "PlantVillage")


def download_plantdoc(out_dir: Path = PLANTDOC_DIR) -> int:
    root = _get_json(f"https://api.github.com/repos/{PD_REPO}/commits/master")["commit"]["tree"]["sha"]
    jobs = []
    for split in ("train", "test"):
        tree = _tree(PD_REPO, _subtree_sha(PD_REPO, root, split), recursive=True)
        for e in tree["tree"]:
            if e["type"] != "blob" or not e["path"].lower().endswith(IMAGE_SUFFIXES) or "/" not in e["path"]:
                continue
            folder, name = e["path"].split("/", 1)
            cls = PLANTDOC_TO_PLANTVILLAGE.get(folder)
            if cls is None:
                continue
            dest_dir = out_dir / split / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            url = PD_RAW + urllib.parse.quote(f"{split}/{e['path']}")
            jobs.append((url, dest_dir / (Path(name).stem + ".jpg"), 512))
    log.info("PlantDoc: %d images queued", len(jobs))
    return _run(jobs, "PlantDoc")


def _sample_tar(url: str, out_dir: Path, per_class: int, class_of) -> int:
    """Stream a .tgz and keep up to per_class images per class. Members are written to our own paths only."""
    counts: dict[str, int] = defaultdict(int)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.lower().endswith(IMAGE_SUFFIXES + (".jpeg",)):
                continue
            cls = class_of(member.name)
            if cls is None or counts[cls] >= per_class:
                continue
            dest = out_dir / cls / (Path(member.name).stem + ".jpg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                data = tar.extractfile(member).read()
                try:
                    img = Image.open(io.BytesIO(data)).convert("RGB")
                    img.thumbnail((512, 512))
                    img.save(dest, "JPEG", quality=90)
                except Exception:
                    continue
            counts[cls] += 1
    total = sum(counts.values())
    log.info("%s: %d images in %d classes", out_dir.name, total, len(counts))
    return total


def download_plant_check(per_class: int = 150, out_dir: Path = PLANT_CHECK_DIR) -> int:
    def imagenette_class(name: str) -> str | None:
        parts = Path(name).parts  # imagenette2-160/train/n01440764/xyz.JPEG
        return f"imagenette_{parts[2]}" if len(parts) == 4 and parts[1] == "train" else None

    def flower_class(name: str) -> str | None:
        parts = Path(name).parts  # flower_photos/daisy/xyz.jpg
        return f"flower_{parts[1]}" if len(parts) == 3 else None

    n = _sample_tar(IMAGENETTE_URL, out_dir / "not_plant", per_class, imagenette_class)
    return n + _sample_tar(FLOWERS_URL, out_dir / "other_plant", per_class, flower_class)


def download(per_class: int = 400, plantdoc: bool = True, plant_check: bool = True) -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_plantvillage(per_class)
    if plantdoc:
        download_plantdoc()
    if plant_check:
        download_plant_check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=400, help="PlantVillage images per class (default 400)")
    parser.add_argument("--no-plantdoc", action="store_true", help="skip the PlantDoc field photos")
    parser.add_argument("--no-plant-check", action="store_true", help="skip the plant-check images")
    args = parser.parse_args()
    download(args.per_class, not args.no_plantdoc, not args.no_plant_check)
