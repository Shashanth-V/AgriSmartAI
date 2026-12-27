#!/usr/bin/env bash
# AgriSmart AI launcher for macOS / Linux.
# First run: creates .venv, installs packages, rebuilds any missing models. Then starts the app.
cd "$(dirname "$0")" || exit 1

fail() { echo; echo "ERROR: $1"; echo; exit 1; }

if [ ! -w . ]; then
  fail "This folder is read-only. Copy the AgriSmart AI folder somewhere you can write to (e.g. your home folder) and run start.sh again."
fi
if [ ! -f requirements.txt ] || [ ! -f app/streamlit_app.py ]; then
  fail "Project files are missing. Make sure you unzipped the whole AgriSmart AI folder and run start.sh from inside it."
fi

PY=""
for cand in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12; do
  if command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.12 was not found (TensorFlow needs exactly Python 3.12)."
  echo "  macOS:  brew install python@3.12   (Homebrew: https://brew.sh)"
  echo "  Linux:  install python3.12 and python3.12-venv with your package manager"
  fail "Install Python 3.12, then run ./start.sh again."
fi

if [ ! -f .venv/.agrismart_installed ]; then
  echo "First-time setup: installing packages. This downloads about 1 GB and can take 5-15 minutes."
  rm -rf .venv
  "$PY" -m venv .venv || fail "Could not create the Python environment (.venv)."
  if ! .venv/bin/python -m pip install --upgrade pip || ! .venv/bin/python -m pip install -r requirements.txt; then
    rm -rf .venv
    fail "Package installation failed. Check your internet connection and free disk space (about 3 GB), then run ./start.sh again."
  fi
  touch .venv/.agrismart_installed
fi

[ -f .env ] || cp .env.example .env

if [ ! -f models/crop_model.joblib ]; then
  .venv/bin/python scripts/train_crop.py || fail "Could not train the crop model."
fi
if [ ! -f models/disease_model.keras ]; then
  [ -d data/raw/plantvillage ] || .venv/bin/python scripts/download_data.py || fail "Could not download the leaf images. Check your internet connection."
  .venv/bin/python scripts/train_disease.py --backbone EfficientNetB0 || fail "Could not train the disease model."
elif [ ! -f models/leaf_reference.npy ]; then
  .venv/bin/python scripts/build_leaf_reference.py || echo "WARNING: leaf check file could not be rebuilt; non-leaf photos won't be filtered."
fi

PORT=$(.venv/bin/python scripts/find_port.py)
[ -n "$PORT" ] || fail "Ports 8501-8520 are all busy. Close other running copies of the app (or restart the computer) and try again."
[ "$PORT" = "8501" ] || echo "Port 8501 is busy (maybe the app is already open?), using port $PORT instead."

echo
echo "Starting AgriSmart AI at http://localhost:$PORT"
echo "Keep this window open while you use the app. Press Ctrl+C here to stop it."
echo
.venv/bin/python -m streamlit run app/streamlit_app.py --server.port "$PORT"
