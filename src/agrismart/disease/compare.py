"""Compare pretrained networks for the disease model, and pick the most efficient one.

Each network turns every photo into a feature vector once (frozen ImageNet weights), and a
logistic-regression classifier is trained on the training features. This "linear probe" is a
fair, fast way to compare how useful each network's features are; only the winner is then
fine-tuned (agrismart.disease.train), because fine-tuning all of them would take hours on a CPU.

Measured for each network: accuracy on PlantVillage (lab photos) and PlantDoc (field photos)
validation and test sets, top-3 accuracy, macro F1, the most common mistakes, the time to
check one photo on this computer, and the model size.

Pick rule (efficiency first): only networks that check a photo within MAX_SLOWDOWN times the
fastest one are considered, so the app stays quick on ordinary computers and training fits on
a laptop. Of those, the best average of lab and field validation accuracy wins; any network
within SELECT_TOLERANCE of it counts as a tie, and the fastest tied one wins.

Run: python -m agrismart.disease.compare [--backbones MobileNetV2 EfficientNetB0 ...]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from agrismart.config import DISEASE_COMPARISON_PATH, IMAGE_SIZE, MODELS_DIR, SEED
from agrismart.disease.backbones import BACKBONES, Backbone
from agrismart.disease.dataset import build_manifest, disease_rows, tf_dataset
from agrismart.logging_setup import get_logger

log = get_logger(__name__)
SELECT_TOLERANCE = 0.01   # 1 percentage point
MAX_SLOWDOWN = 3.0


def feature_model(backbone: Backbone):
    import tensorflow as tf

    base = backbone.build()
    base.trainable = False
    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = base(backbone.preprocess(inputs), training=False)
    return tf.keras.Model(inputs, tf.keras.layers.GlobalAveragePooling2D()(x)), base.count_params()


def embed(model, paths, batch_size: int = 64) -> np.ndarray:
    return model.predict(tf_dataset(paths, batch_size=batch_size), verbose=0)


def latency_ms(model, runs: int = 30) -> float:
    """Median time to check a single photo (batch of 1), after warm-up."""
    x = np.random.default_rng(SEED).uniform(0, 255, (1,) + IMAGE_SIZE + (3,)).astype("float32")
    for _ in range(5):
        model(x, training=False)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        model(x, training=False)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def top_k_accuracy(probs: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    return float(np.mean([yi in row for yi, row in zip(y, np.argsort(probs, axis=1)[:, -k:], strict=True)]))


def top_confusions(y: np.ndarray, pred: np.ndarray, classes: list[str], n: int = 5) -> list[dict]:
    pairs: dict[tuple[int, int], int] = {}
    for a, b in zip(y, pred, strict=True):
        if a != b:
            pairs[(a, b)] = pairs.get((a, b), 0) + 1
    worst = sorted(pairs.items(), key=lambda kv: -kv[1])[:n]
    return [{"true": classes[a], "predicted": classes[b], "count": c} for (a, b), c in worst]


def evaluate(probs: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import f1_score

    pred = probs.argmax(1)
    return {"accuracy": round(float((pred == y).mean()), 4), "top3_accuracy": round(top_k_accuracy(probs, y), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 4), "n": int(len(y))}


def probe(backbone: Backbone, classes: list[str], manifest) -> dict:
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tf.keras.backend.clear_session()
    model, params = feature_model(backbone)
    rows = {s: disease_rows(manifest, s) for s in ("train", "val", "test")}

    t = time.perf_counter()
    feats = {s: embed(model, r.path) for s, r in rows.items()}
    n_images = sum(len(r) for r in rows.values())
    throughput = n_images / (time.perf_counter() - t)

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))
    clf.fit(feats["train"], rows["train"].label.to_numpy())

    result = {"backbone": backbone.name, "description": backbone.description, "params_millions": round(params / 1e6, 2),
              "size_mb": round(params * 4 / 1e6, 1), "latency_ms": round(latency_ms(model), 1),
              "throughput_images_per_s": round(throughput, 1), "feature_size": int(feats["train"].shape[1])}
    for split in ("val", "test"):
        for source, key in (("plantvillage", "lab"), ("plantdoc", "field")):
            mask = (rows[split].source == source).to_numpy()
            y = rows[split].label.to_numpy()[mask]
            probs = clf.predict_proba(feats[split][mask])
            result[f"{split}_{key}"] = evaluate(probs, y)
            if split == "test":
                result[f"test_{key}"]["top_confusions"] = top_confusions(y, probs.argmax(1), classes)
    result["val_score"] = round((result["val_lab"]["accuracy"] + result["val_field"]["accuracy"]) / 2, 4)
    log.info("%s: val lab %.3f, val field %.3f, %.0f ms/photo", backbone.name, result["val_lab"]["accuracy"],
             result["val_field"]["accuracy"], result["latency_ms"])
    return result


def choose(results: list[dict]) -> tuple[str, str]:
    fastest = min(r["latency_ms"] for r in results)
    quick = [r for r in results if r["latency_ms"] <= MAX_SLOWDOWN * fastest]
    best = max(r["val_score"] for r in quick)
    tied = [r for r in quick if r["val_score"] >= best - SELECT_TOLERANCE]
    winner = min(tied, key=lambda r: r["latency_ms"])
    reason = (f"{winner['backbone']} has the best average validation accuracy ({winner['val_score']:.1%}) of the "
              f"networks that check a photo within {MAX_SLOWDOWN:g}x the time of the fastest")
    others = [r["backbone"] for r in tied if r is not winner]
    if winner["val_score"] < best:
        reason = (f"{winner['backbone']} is within {SELECT_TOLERANCE:.0%} of the best quick network "
                  f"({winner['val_score']:.1%} vs {best:.1%}) and faster")
    elif others:
        reason += f"; {', '.join(others)} came within {SELECT_TOLERANCE:.0%} but {winner['backbone']} is faster"
    slow = [r for r in results if r not in quick and r["val_score"] > winner["val_score"]]
    for r in slow:
        reason += (f". {r['backbone']} scored higher ({r['val_score']:.1%}) but takes {r['latency_ms']:.0f} ms per "
                   f"photo ({r['latency_ms'] / fastest:.0f}x the fastest); train it with --backbone {r['backbone']} "
                   "if speed and size don't matter")
    return winner["backbone"], reason


def _saved_results(n_train: int, n_classes: int) -> dict[str, dict]:
    """Results from an earlier, interrupted run on the same data, so they needn't be recomputed."""
    try:
        old = json.loads(DISEASE_COMPARISON_PATH.read_text())
    except (OSError, ValueError):
        return {}
    if old.get("n_train") != n_train or old.get("n_classes") != n_classes:
        return {}
    return {r["backbone"]: r for r in old.get("results", [])}


def compare(names: list[str] | None = None, resume: bool = True) -> dict:
    classes, manifest = build_manifest()
    report = {
        "method": "Frozen ImageNet features + logistic regression (linear probe), same split for every network.",
        "pick_rule": f"Only networks within {MAX_SLOWDOWN:g}x the fastest per photo; of those, best mean of lab and "
                     f"field validation accuracy, with ties (within {SELECT_TOLERANCE:.0%}) going to the faster one.",
        "n_classes": len(classes),
        "n_train": int(len(disease_rows(manifest, "train"))),
        "results": [], "complete": False,
    }
    saved = _saved_results(report["n_train"], report["n_classes"]) if resume else {}
    MODELS_DIR.mkdir(exist_ok=True)
    for name in names or list(BACKBONES):
        if name in saved:
            log.info("%s: using the result saved by an earlier run", name)
            report["results"].append(saved[name])
        else:
            report["results"].append(probe(BACKBONES[name], classes, manifest))
        DISEASE_COMPARISON_PATH.write_text(json.dumps(report, indent=2))  # save progress after each network
    winner, reason = choose(report["results"])
    report |= {"chosen": winner, "reason": reason, "complete": True}
    DISEASE_COMPARISON_PATH.write_text(json.dumps(report, indent=2))
    log.info("Chosen: %s (%s)", winner, reason)
    return report


def print_table(report: dict) -> None:
    print(f"\n{'Network':<18}{'Lab val':>9}{'Field val':>11}{'Lab test':>10}{'Field test':>12}"
          f"{'ms/photo':>10}{'MB':>7}")
    for r in report["results"]:
        print(f"{r['backbone']:<18}{r['val_lab']['accuracy']:>9.1%}{r['val_field']['accuracy']:>11.1%}"
              f"{r['test_lab']['accuracy']:>10.1%}{r['test_field']['accuracy']:>12.1%}{r['latency_ms']:>10.0f}"
              f"{r['size_mb']:>7.0f}")
    print(f"\nChosen: {report['chosen']}. {report['reason']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbones", nargs="*", choices=list(BACKBONES))
    parser.add_argument("--fresh", action="store_true", help="ignore results saved by an earlier run")
    args = parser.parse_args()
    print_table(compare(args.backbones, resume=not args.fresh))
