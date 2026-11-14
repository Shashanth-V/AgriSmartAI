"""Train the soil-test crop recommendation model.

Compares several classifiers first (agrismart.crop.compare) and trains the chosen one, unless
--model is given. Pipeline: StandardScaler -> classifier, with a LabelEncoder for crop names.
Feature importance is measured by permutation on the test split, so it works for any model.
Saves models/crop_model.joblib (pipeline + encoder + feature names + importance) and models/crop_metrics.json.

Run: python -m agrismart.crop.train [--model "Random forest"]   (or scripts/train_crop.py)
"""
from __future__ import annotations

import argparse
import json

import joblib
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

from agrismart.config import CROP_FEATURES, CROP_METRICS_PATH, CROP_MODEL_PATH, MODELS_DIR, SEED
from agrismart.crop.compare import CANDIDATES, compare, load_split, make_pipeline
from agrismart.logging_setup import get_logger

log = get_logger(__name__)
DEFAULT_MODEL = "Random forest"


def build_pipeline(name: str = DEFAULT_MODEL):
    return make_pipeline(name)


def train(model_name: str | None = None) -> dict:
    reason = None
    if model_name is None:
        report = compare()
        model_name, reason = report["chosen"], report["reason"]
        log.info("Chosen: %s (%s)", model_name, reason)
    encoder, X_train, X_test, y_train, y_test = load_split()

    pipeline = build_pipeline(model_name)
    cv = cross_val_score(pipeline, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    log.info("5-fold CV accuracy: %.4f (+/- %.4f)", cv.mean(), cv.std())
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    log.info("Test accuracy: %.4f", acc)
    print(classification_report(y_test, preds, target_names=encoder.classes_))

    perm = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=SEED, n_jobs=-1)
    raw = perm.importances_mean.clip(min=0)
    importance = {f: round(float(v / raw.sum()), 4) for f, v in zip(CROP_FEATURES, raw, strict=True)}
    metrics = {
        "model": model_name,
        "test_accuracy": round(acc, 4),
        "cv_accuracy_mean": round(cv.mean(), 4),
        "cv_accuracy_std": round(cv.std(), 4),
        "n_rows": int(len(X_train) + len(X_test)),
        "crops": encoder.classes_.tolist(),
        "feature_importance": importance,
        "feature_importance_method": "permutation importance on the test split (share of the accuracy drop)",
    }
    if reason:
        metrics["chosen_because"] = reason
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "encoder": encoder, "features": CROP_FEATURES, "importance": importance,
                 "model_name": model_name}, CROP_MODEL_PATH)
    CROP_METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    log.info("Saved model to %s", CROP_MODEL_PATH)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=list(CANDIDATES), help="skip the comparison and train this model")
    train(parser.parse_args().model)
