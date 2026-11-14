"""Central configuration: file locations, settings and tunable constants.

Everything that a developer might want to change lives here, so no other module
hard-codes a path, threshold or model name. User settings (API keys, Ollama model)
come from environment variables or the project's .env file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ----------------------------------------------------------------- paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CROP_CSV = RAW_DATA_DIR / "Crop_recommendation.csv"
PLANTVILLAGE_DIR = RAW_DATA_DIR / "plantvillage"
PLANTDOC_DIR = RAW_DATA_DIR / "plantdoc"              # field photos, split into train/ and test/
PLANT_CHECK_DIR = RAW_DATA_DIR / "plant_check"        # not_plant/ and other_plant/ photos
ECOCROP_DB = RAW_DATA_DIR / "EcoCrop_DB.csv"          # full FAO EcoCrop database
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

CROP_MODEL_PATH = MODELS_DIR / "crop_model.joblib"
CROP_METRICS_PATH = MODELS_DIR / "crop_metrics.json"
CROP_COMPARISON_PATH = MODELS_DIR / "crop_model_comparison.json"
DISEASE_MODEL_PATH = MODELS_DIR / "disease_model.keras"
DISEASE_CLASSES_PATH = MODELS_DIR / "disease_classes.json"   # class names, metrics and calibrated thresholds
DISEASE_COMPARISON_PATH = MODELS_DIR / "disease_model_comparison.json"
LEAF_REFERENCE_PATH = MODELS_DIR / "leaf_reference.npy"
PLANT_CHECK_PATH = MODELS_DIR / "plant_check.npz"
CROP_TABLE_PATH = DATA_DIR / "crop_requirements.csv"  # EcoCrop rows for the crops the field planner suggests

SEED = 42

# ----------------------------------------------------------------- crop model

CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CROP_N_ESTIMATORS = 300
CROP_TEST_SIZE = 0.2
CROP_TOP_K = 3
CROP_LOW_CONFIDENCE = 0.40

# ----------------------------------------------------------------- disease model

IMAGE_SIZE = (224, 224)
DISEASE_EPOCHS = 60              # classifier head on precomputed features (seconds; stops early)
DISEASE_FINE_TUNE_EPOCHS = 15    # fine-tuning the network's top layers (about 1.5 min each on a laptop)
DISEASE_FINE_TUNE_LAYERS = 40
DISEASE_BATCH_SIZE = 32
DISEASE_TOP_K = 3

# Out-of-distribution (not-a-leaf) check. Fallback values (measured on the first, 12-class model);
# training calibrates new ones and stores them in models/disease_classes.json.
LEAF_REJECT_BELOW = 0.58
LEAF_UNSURE_BELOW = 0.64
LEAF_MIN_CONFIDENCE = 0.50
LEAF_NEIGHBOURS = 5

# "Is this a plant?" check (models/plant_check.npz): below this probability the photo is rejected.
PLANT_MIN_PROBABILITY = 0.5

# ----------------------------------------------------------------- field planner (no soil test)

CLIMATE_YEARS = 5          # past years of daily weather used to judge each crop's season
FORECAST_DAYS = 7
SOIL_NEARBY_KM = 2.0       # SoilGrids leaves out towns; try points this far away when the spot has no data
FIELD_TOP_CROPS = 6        # crops shown as cards
CACHE_FORECAST_S = 30 * 60
CACHE_HISTORY_S = 24 * 3600
CACHE_SOIL_S = 7 * 24 * 3600

# Upload limits
MAX_UPLOAD_MB = 15
MIN_IMAGE_SIDE_PX = 100
MAX_ASPECT_RATIO = 4.0
MAX_IMAGE_PIXELS = 60_000_000

# ----------------------------------------------------------------- user settings (.env)

ENV_FILE_NAMES = (".env", ".env.txt", "env.txt")  # Windows Notepad often adds .txt


def load_env_file(root: Path = PROJECT_ROOT) -> Path | None:
    """Load KEY=VALUE lines from the first .env-style file found. Real environment variables win.

    Tolerates a UTF-8 BOM (Notepad), quotes, spaces around '=', and 'export ' prefixes.
    Returns the file used, or None.
    """
    path = next((root / n for n in ENV_FILE_NAMES if (root / n).is_file()), None)
    if path is None:
        return None
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    except OSError:
        return None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key):
            os.environ[key] = value
    return path


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    ollama_model: str = ""
    ollama_host: str = "http://localhost:11434"
    claude_model: str = "claude-sonnet-5-5"
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_s: int = 30
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        load_env_file()
        env = os.environ.get
        return cls(
            anthropic_api_key=env("ANTHROPIC_API_KEY", "").strip(),
            gemini_api_key=env("GEMINI_API_KEY", "").strip(),
            ollama_model=env("OLLAMA_MODEL", "").strip(),
            ollama_host=env("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/"),
            claude_model=env("AGRISMART_CLAUDE_MODEL", cls.claude_model).strip(),
            gemini_model=env("AGRISMART_GEMINI_MODEL", cls.gemini_model).strip(),
            log_level=env("AGRISMART_LOG_LEVEL", "INFO").strip().upper(),
        )


_settings: Settings | None = None


def get_settings() -> Settings:
    """Settings are read once per process."""
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings
