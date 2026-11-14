"""Compare classifiers for the soil-test crop model, and pick the most efficient one.

Every model is a pipeline (StandardScaler -> classifier) scored the same way: 5-fold
stratified cross-validation on the training split, accuracy on the held-out test split,
the crops it confuses, training time, time to answer one request, and saved size.

It also checks honesty: the app shows a confidence and warns "no crop is a clear match", so a
model must be able to say it is unsure. Each model sees random readings spread across the
training ranges (most match no crop) and we record its average top confidence.

Pick rule: ignore models whose average confidence on those random readings is above
MAX_UNUSUAL_CONFIDENCE; take the most accurate of the rest (cross-validation). A model within
SELECT_TOLERANCE of it wins instead only if it answers at least twice as fast.

Run: python -m agrismart.crop.compare
"""
from __future__ import annotations

import io
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from agrismart.config import (
    CROP_COMPARISON_PATH,
    CROP_CSV,
    CROP_FEATURES,
    CROP_N_ESTIMATORS,
    CROP_TEST_SIZE,
    MODELS_DIR,
    SEED,
)
from agrismart.logging_setup import get_logger

log = get_logger(__name__)
SELECT_TOLERANCE = 0.005   # half a percentage point
MAX_UNUSUAL_CONFIDENCE = 0.8
N_UNUSUAL = 500

CANDIDATES = {
    "Random forest": lambda: RandomForestClassifier(n_estimators=CROP_N_ESTIMATORS, random_state=SEED, n_jobs=-1),
    "Extra trees": lambda: ExtraTreesClassifier(n_estimators=CROP_N_ESTIMATORS, random_state=SEED, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
    "Naive Bayes": GaussianNB,
    "k-nearest neighbours": lambda: KNeighborsClassifier(n_neighbors=5),
    "Support vector machine": lambda: SVC(probability=True, random_state=SEED),
    "Logistic regression": lambda: LogisticRegression(max_iter=5000),
    "Decision tree": lambda: DecisionTreeClassifier(random_state=SEED),
}


def make_pipeline(name: str) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", CANDIDATES[name]())])


def load_split():
    df = pd.read_csv(CROP_CSV)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"])
    X_train, X_test, y_train, y_test = train_test_split(df[CROP_FEATURES], y, test_size=CROP_TEST_SIZE, stratify=y,
                                                        random_state=SEED)
    return encoder, X_train, X_test, y_train, y_test


def _size_kb(obj) -> float:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return round(buf.tell() / 1024, 1)


def unusual_readings(X_train: pd.DataFrame, n: int = N_UNUSUAL) -> pd.DataFrame:
    """Random readings spread evenly across each feature's training range."""
    rng = np.random.default_rng(SEED)
    return pd.DataFrame({c: rng.uniform(X_train[c].min(), X_train[c].max(), n) for c in X_train.columns})


def evaluate(name: str, encoder, X_train, X_test, y_train, y_test) -> dict:
    cv = cross_val_score(make_pipeline(name), X_train, y_train,
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
    pipe = make_pipeline(name)
    t = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t
    pred = pipe.predict(X_test)
    one = X_test.iloc[[0]]
    pipe.predict_proba(one)
    times = []
    for _ in range(30):
        t = time.perf_counter()
        pipe.predict_proba(one)
        times.append((time.perf_counter() - t) * 1000)
    proba = pipe.predict_proba(X_test)
    unusual = float(pipe.predict_proba(unusual_readings(X_train)).max(axis=1).mean())
    wrong = pd.Series([f"{encoder.classes_[a]} -> {encoder.classes_[b]}"
                       for a, b in zip(y_test, pred, strict=True) if a != b]).value_counts()
    return {
        "model": name, "cv_accuracy_mean": round(float(cv.mean()), 4), "cv_accuracy_std": round(float(cv.std()), 4),
        "test_accuracy": round(float((pred == y_test).mean()), 4), "test_errors": int((pred != y_test).sum()),
        "test_log_loss": round(float(log_loss(y_test, proba, labels=range(len(encoder.classes_)))), 4),
        "unusual_confidence": round(unusual, 3),
        "confusions": wrong.head(5).to_dict(), "fit_seconds": round(fit_s, 2),
        "predict_ms": round(float(np.median(times)), 2), "size_kb": _size_kb(pipe),
    }


def choose(results: list[dict]) -> tuple[str, str]:
    honest = [r for r in results if r["unusual_confidence"] <= MAX_UNUSUAL_CONFIDENCE] or results
    best = max(honest, key=lambda r: r["cv_accuracy_mean"])
    faster = [r for r in honest if r is not best and r["predict_ms"] * 2 <= best["predict_ms"]
              and r["cv_accuracy_mean"] >= best["cv_accuracy_mean"] - SELECT_TOLERANCE]
    winner = min(faster, key=lambda r: r["predict_ms"]) if faster else best
    reason = (f"{winner['model']} is the most accurate model ({winner['cv_accuracy_mean']:.2%} cross-validation) "
              "that still says when it is unsure" if winner is best else
              f"{winner['model']} is within {SELECT_TOLERANCE:.1%} of the most accurate honest model and answers "
              "at least twice as fast")
    overconfident = [r["model"] for r in results if r["unusual_confidence"] > MAX_UNUSUAL_CONFIDENCE]
    if overconfident:
        reason += (f". Left out because they are over {MAX_UNUSUAL_CONFIDENCE:.0%} sure even about readings that "
                   f"match no crop: {', '.join(overconfident)}")
    return winner["model"], reason


def compare() -> dict:
    encoder, X_train, X_test, y_train, y_test = load_split()
    results = []
    for name in CANDIDATES:
        results.append(evaluate(name, encoder, X_train, X_test, y_train, y_test))
        log.info("%s: CV %.4f, test %.4f, %.1f ms", name, results[-1]["cv_accuracy_mean"],
                 results[-1]["test_accuracy"], results[-1]["predict_ms"])
    winner, reason = choose(results)
    report = {"method": "5-fold stratified cross-validation on the training split, plus the held-out test split.",
              "pick_rule": f"Most accurate (CV) of the models whose average confidence on random readings is at most "
                           f"{MAX_UNUSUAL_CONFIDENCE:.0%}; a model within {SELECT_TOLERANCE:.1%} wins only if it is "
                           "at least twice as fast.",
              "results": sorted(results, key=lambda r: -r["cv_accuracy_mean"]), "chosen": winner, "reason": reason}
    MODELS_DIR.mkdir(exist_ok=True)
    CROP_COMPARISON_PATH.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    r = compare()
    print(f"\n{'Model':<24}{'CV acc':>9}{'Test acc':>10}{'Unusual':>9}{'ms':>7}{'KB':>9}")
    for x in r["results"]:
        print(f"{x['model']:<24}{x['cv_accuracy_mean']:>9.2%}{x['test_accuracy']:>10.2%}"
              f"{x['unusual_confidence']:>9.0%}{x['predict_ms']:>7.1f}{x['size_kb']:>9.0f}")
    print(f"\nChosen: {r['chosen']}. {r['reason']}.")
