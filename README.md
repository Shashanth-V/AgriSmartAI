# AgriSmart AI

Crop and watering advice from just a field's location (no soil test needed), plant disease detection from a photo, and an AI farming advisor, in one Streamlit app.

## What it does

| Tab | What the farmer gives | What they get |
|---|---|---|
| 📍 **What to grow** | A photo of the field (its GPS location is read from the photo), or "Use my current location", or a village name | Live weather and 7-day forecast, soil from satellite-based soil maps, the best crops to plant now (with or without irrigation), the best month to plant on rain alone, fruit trees that suit the place, and how much to water this week in litres per acre |
| 🍃 **Plant health check** | A leaf photo (upload or take one with the camera) | Is it a plant? Which plant? Which disease (14 plants, 26 diseases)? What causes it and what to do |
| 🧪 **I have a soil test** | N, P, K, pH and climate readings | The top 3 of 22 crops, with confidence |
| 📊 **About the models** | | How each model was chosen and how well it does on photos and data it never saw |

## Quick start

**Windows:** extract the zip first (right-click > Extract All, ideally to a short path like `C:\AgriSmart_AI`). Install [Python 3.12](https://www.python.org/downloads/release/python-31210/) and tick "Add python.exe to PATH". Then double-click `start.bat`.

**macOS / Linux:** install Python 3.12 (`brew install python@3.12` on macOS), then run `./start.sh`.

The first run creates a `.venv` folder and installs the packages (TensorFlow is large, so this takes a while). After that the app opens at http://localhost:8501. Later runs start in seconds. The "What to grow" tab needs an internet connection (for weather and soil maps); everything else works offline.

Python 3.12 is required because TensorFlow does not support 3.13 or newer yet.

## How "What to grow" works

Most small farmers never get a soil test, so this tab works from the location alone:

1. **Location:** read from the photo's EXIF GPS tags (phone photos taken with location on), the browser's location (phone GPS; works on `localhost` or an `https://` address), a place search, or typed coordinates.
2. **Weather:** [Open-Meteo](https://open-meteo.com) (free, no key): current weather, 7-day forecast with rain chance and evapotranspiration, and 6 years of daily history.
3. **Soil:** [ISRIC SoilGrids](https://soilgrids.org) (250 m global maps): pH, sand/silt/clay (texture), organic carbon, nitrogen for the top 30 cm. Towns aren't mapped, so the app tries points 2 km away. If the service is down or has no data, the farmer picks a soil type (black, red, alluvial, laterite...). Phosphorus and potassium aren't on any soil map; the page points to a soil test for those.
4. **Crops:** the [FAO EcoCrop](https://gaez.fao.org/pages/ecocrop) temperature, rainfall, pH and texture needs of 65 crops common in India, scored against what the weather actually did over each crop's season in each of the last 5 years ([method](docs/3_System_Design.txt)). Frost and heat lower the score; with irrigation, too little rain doesn't count but the watering needed is shown.
5. **Watering:** an FAO-56 daily soil-water balance on the forecast: crop water use (crop coefficient × evapotranspiration) minus effective rain, with "wait, rain expected" logic and sandy/loamy/clay soil differences. Shown in mm and litres per acre.

Results are cached (forecast 30 min, history 1 day, soil 1 week), so changing a setting is instant. The first lookup of a place takes 10-40 seconds, mostly waiting for SoilGrids.

## Connecting an AI model to the advisor

The advisor works without any setup, using built-in template advice. To get AI-written advice, open the `.env` file in the project folder (the start script creates it from `.env.example`), fill in one option, and restart the app. The sidebar in the app (open it with the arrows at the top left) shows which one is active.

- **Claude API:** paste your key after `ANTHROPIC_API_KEY=` (get one at https://console.anthropic.com).
- **Gemini API:** paste your key after `GEMINI_API_KEY=` (get one at https://aistudio.google.com/apikey).
- **Local model with Ollama (free, runs offline):** the recommended local model is **`qwen3:8b`** (about 5 GB, runs well on 16 GB of RAM). Install Ollama from https://ollama.com, run `ollama pull qwen3:8b`, then set `OLLAMA_MODEL=qwen3:8b` in `.env`. The app talks to Ollama over its local HTTP API at `OLLAMA_HOST` (default `http://localhost:11434`), so Ollama just needs to be running.

If several are set, the app tries Claude, then Gemini, then Ollama, and falls back to template advice if none respond (bad key, no internet, Ollama not running, or a 30-second timeout). Keep `.env` private; it holds your keys. On Windows, a `.env` that Notepad saved as `.env.txt` also works.

## Models and how they were chosen

Each model was picked by a written rule over measured results; the full reports are in `models/*.json` and the **About the models** tab.

**Disease model.** Five ImageNet networks were compared on the same split (frozen features + logistic regression), on lab photos (PlantVillage) and field photos (PlantDoc):

| Network | Lab (val) | Field (val) | Lab (test) | Field (test) | ms per photo | Size |
|---|---|---|---|---|---|---|
| MobileNetV2 (first version) | 92.7% | 49.6% | 92.8% | 48.7% | 30 | 9 MB |
| MobileNetV3Large | 96.4% | 52.7% | 96.0% | 49.1% | 37 | 12 MB |
| EfficientNetB0 **← chosen** | 95.9% | 56.4% | 96.4% | 48.7% | 75 | 16 MB |
| EfficientNetV2B0 | 96.1% | 56.1% | 96.2% | 50.0% | 80 | 24 MB |
| ConvNeXtTiny | 96.7% | 59.3% | 96.2% | 57.2% | 182 | 111 MB |

Rule: only networks within 3× the fastest per photo (so the app stays quick on ordinary computers and retrains on a laptop); best mean of lab and field validation accuracy wins. **EfficientNetB0** won; ConvNeXt-Tiny is about 2 points better but 6× slower and 5× bigger (train it with `--backbone ConvNeXtTiny` if that doesn't matter). It was then fine-tuned (linear probe, then fine-tune the top 40 layers with augmentation). On held-out test photos:

| | Lab photos | Field photos |
|---|---|---|
| All 38 classes (top-1) | 96.2% | 55.1% |
| All 38 classes (right answer in top 3) | 99.6% | 84.8% |
| The first version's 12 classes: first version | 89.8% | 35.6% |
| The first version's 12 classes: new model (choosing from 38) | 94.4% | 49.4% |

**Soil-test crop model.** Eight classifiers, 5-fold cross-validation, plus an honesty check: each sees 500 random readings that match no crop, and its average confidence is recorded (the app warns "no crop is a clear match", so a model that is always sure can't be used).

| Model | Cross-validation | Test | Sure about random readings | ms per answer |
|---|---|---|---|---|
| Naive Bayes | 99.5% | 99.6% | 98% | 0.3 |
| Random forest **← chosen** | 99.3% | 99.6% | 35% | 30.1 |
| Extra trees | 99.2% | 99.6% | 31% | 29.1 |
| Gradient boosting | 99.2% | 98.9% | 80% | 108.2 |
| Decision tree | 98.5% | 98.0% | 100% | 0.2 |
| Support vector machine | 97.9% | 98.4% | 26% | 0.2 |
| Logistic regression | 96.8% | 97.3% | 78% | 0.3 |
| k-nearest neighbours | 96.5% | 98.0% | 86% | 0.3 |

Rule: leave out models over 80% sure on random readings, take the most accurate of the rest. Naive Bayes is slightly more accurate but 98% sure of nonsense, so the **random forest** stays.

## Data

| Data | Used for | Source and licence |
|---|---|---|
| Crop_recommendation.csv (2,200 rows) | Soil-test crop model | Kaggle crop recommendation dataset |
| PlantVillage, 38 classes, up to 400 photos each (14,731) | Disease model | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) |
| PlantDoc, 2,578 field photos mapped to PlantVillage classes | Disease model (field photos) | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset), CC BY 4.0 |
| Imagenette (1,500) and TF flower photos (750) | "Is this a plant?" check only | [fast.ai Imagenette](https://github.com/fastai/imagenette) (ImageNet subset, research use), [TensorFlow flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers) (CC BY) |
| FAO EcoCrop database | Field planner crop needs | via [OpenCLIM/ecocrop](https://github.com/OpenCLIM/ecocrop), Open Government Licence |

`scripts/download_data.py` fetches the images (about 450 MB); they are only needed for retraining.

## Safety checks

The app is built to cope with careless use and never show a crash:

- **Not a plant:** a small classifier on the disease model's own image features answers "is this a plant?" first. Screenshots, documents, people, animals and objects are turned away. On test photos: 100% of 230 everyday photos and 100% of 120 generated screenshots/documents were turned away; 0% of lab leaves and 0% of field leaves were wrongly turned away; 3% of flowers got a diagnosis.
- **Not a leaf the app knows:** plant photos are compared with about 7,700 training leaves in the model's feature space (`leaf_check.py`). Flowers, whole fields and unknown plants are told which plants the app can check. Thresholds are calibrated on validation photos at training time and stored in `models/disease_classes.json`.
- **Unsure results:** if the photo only loosely matches the training leaves, or the model's confidence is under 50%, the result is labelled a guess and no treatment advice is shown.
- **Bad uploads:** HEIC, PDF, GIF/animated, empty, corrupt, renamed non-images, images under 100 px, very long and thin images, flat single-colour images and files over 15 MB each get a plain-language message. CMYK, transparent PNG, WebP and rotated phone photos are handled.
- **Location and web services:** photos without GPS, refused location permission, insecure (http) pages, unknown place names, no internet, slow or busy services, and unmapped soil each get a specific message and a way forward. Only the weather is required.
- **Crop inputs:** every box has hard limits, and the app warns when a value is outside the range the model learned from, when N, P and K are all zero, when no crop is a clear match, and when you change the readings after getting results.
- **Advisor:** language-model failures fall back to template advice silently, and the prompt keeps the model on agriculture only.
- **Start scripts:** they check for Python 3.12, warn if you run `start.bat` from inside the zip or from a very long folder path, redo a half-finished install, and pick another port if 8501 is busy.

Known limits: the disease model knows 14 plants (not rice, wheat, cotton or sugarcane); field photos are much harder than lab photos (55.1% vs 96.2% correct on test photos), so clear close-ups of one leaf work best. Field-planner scores use climate and soil only (no pests, markets or local crop calendars), so the "best month" can occasionally suggest a crop outside its usual local season; check plans with the local agriculture office.

## Project structure

```
AgriSmart_AI/
├── start.bat / start.sh            One-click launchers (Windows / macOS-Linux)
├── .env.example                    Settings template: API keys, Ollama model
├── requirements.txt                Pinned runtime packages
├── requirements-dev.txt            Test and lint tools
├── pyproject.toml                  Project metadata, pytest and ruff settings
├── .streamlit/config.toml          Upload size limit, colours and theme, hides error details
│
├── src/agrismart/                  The core package: all ML and business logic, no UI
│   ├── config.py                   Paths, thresholds, model settings, .env loading
│   ├── logging_setup.py            Console + rotating file log (logs/agrismart.log)
│   ├── field/                      "What to grow": no soil test needed
│   │   ├── location.py             GPS from photos, coordinates, place search and names
│   │   ├── weather.py              Open-Meteo forecast and daily history
│   │   ├── soil.py                 SoilGrids lookup, texture triangle, soil-type presets
│   │   ├── suitability.py          FAO EcoCrop scoring of 65 crops, best planting month
│   │   ├── water.py                FAO-56 weekly watering plan
│   │   ├── planner.py              Parallel cached lookups, recommendations
│   │   ├── crop_list.py            The 65 crops: names, crop coefficients
│   │   └── http.py                 Timeouts and friendly errors for web calls
│   ├── crop/
│   │   ├── schema.py               Input fields, hard limits, validation, warnings
│   │   ├── predictor.py            CropRecommender: load model, top-3 crops
│   │   ├── compare.py              Compare 8 classifiers and pick one
│   │   └── train.py                Training pipeline
│   ├── disease/
│   │   ├── images.py               Upload validation and preprocessing
│   │   ├── plant_check.py          "Is this a plant?" classifier
│   │   ├── leaf_check.py           Not-a-known-leaf detection (out-of-distribution)
│   │   ├── predictor.py            DiseaseDetector: checks, plant, diagnosis
│   │   ├── knowledge.py            Cause, symptoms, treatment, prevention per disease
│   │   ├── dataset.py              Train / validation / test split, image pipeline
│   │   ├── backbones.py            The 5 candidate pretrained networks
│   │   ├── compare.py              Compare networks and pick one
│   │   ├── train.py                Fine-tune, test, calibrate the safety checks
│   │   └── data.py                 Download PlantVillage, PlantDoc, plant-check photos
│   ├── advisor/
│   │   ├── service.py              Advisor: provider chain with template fallback
│   │   ├── providers.py            Claude, Gemini, Ollama clients
│   │   ├── prompts.py              System prompt and prompt builders
│   │   └── templates.py            Offline rule-based advice
│   └── utils/                      Port finder, label formatting, small cache
│
├── app/                            Streamlit web app (UI only)
│   ├── streamlit_app.py            Entry point: wires the tabs together
│   └── components/                 One file per tab, shared styles (ui.py), photo input, location button, sidebar, resources
│
├── scripts/                        Command-line entry points
│   ├── train_crop.py, train_disease.py, download_data.py
│   ├── build_crop_table.py         Rebuild data/crop_requirements.csv from EcoCrop
│   ├── build_leaf_reference.py     Rebuild the not-a-leaf reference
│   └── find_port.py                Used by the start scripts
│
├── tests/                          129 automated tests (pytest), none need the internet
├── data/crop_requirements.csv      EcoCrop needs of the 65 field-planner crops
├── data/raw/                       Crop CSV, EcoCrop database, training images
├── models/                         Trained models, reports, calibrated thresholds
│   └── previous_v1/                The first version's models, kept for comparison and rollback
└── docs/                           Beginner guide and system design
```

The rule is one direction of dependency: `app` uses `agrismart`, `agrismart` never imports Streamlit. Every tunable number (thresholds, limits, model names) lives in `src/agrismart/config.py`.

## Retraining

The trained models are included, so this is optional. On Windows use `.venv\Scripts\python.exe` instead of `.venv/bin/python`.

```bash
.venv/bin/python scripts/download_data.py      # images (~450 MB), only if data/raw is missing
.venv/bin/python scripts/train_crop.py         # compares 8 classifiers, trains the chosen one (~1 min)
.venv/bin/python scripts/train_disease.py      # compares 5 networks, fine-tunes the chosen one,
                                               # calibrates the safety checks (~30 min on a laptop CPU)
.venv/bin/python scripts/train_disease.py --backbone EfficientNetB0   # skip the comparison
.venv/bin/python -m agrismart.disease.compare  # only the network comparison (PYTHONPATH=src)
.venv/bin/python scripts/build_crop_table.py   # after editing src/agrismart/field/crop_list.py
```

Training writes to `models/_new/` and only replaces the live models when every step succeeds. To go back to the first version, copy the files from `models/previous_v1/` into `models/`.

## Development

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest              # all 129 tests
.venv/bin/python -m pytest -m "not slow"  # skip the tests that load TensorFlow models
.venv/bin/ruff check src app scripts tests
```

Logs go to `logs/agrismart.log` (rotated at 2 MB). Set `AGRISMART_LOG_LEVEL=DEBUG` in `.env` for more detail.

## Learn more

- `docs/1_AI_Basics.txt` and `docs/2_How_AgriSmart_Works.txt` explain the project from scratch, for someone new to AI.
- `docs/3_System_Design.txt` covers the architecture of the whole project and of the two prediction models.
