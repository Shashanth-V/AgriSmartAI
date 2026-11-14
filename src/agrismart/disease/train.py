"""Train the plant disease model: pick the best pretrained network, fine-tune it, then calibrate the safety checks.

1. Compare candidate networks (agrismart.disease.compare), unless --backbone is given.
2. Fine-tune the chosen one on PlantVillage + PlantDoc: stage 1 trains a new classifier head on
   features from the frozen network (computed once, so it takes seconds), stage 2 fine-tunes the
   top layers with augmented photos at a low learning rate, stopping after 3 epochs without
   improvement. Field photos count as much as lab photos when picking the best epoch.
3. Test on held-out lab and field photos, and against the previous model on the classes it knew.
4. Build the not-a-leaf reference, train the "is this a plant?" check, and calibrate the
   thresholds on validation photos (never on test photos).

Everything is written to models/_new/ first and moved into models/ only when all steps succeed.
Run: python -m agrismart.disease.train [--backbone EfficientNetB0]   (or scripts/train_disease.py)
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import date

import numpy as np

from agrismart.config import (
    DISEASE_BATCH_SIZE,
    DISEASE_CLASSES_PATH,
    DISEASE_EPOCHS,
    DISEASE_FINE_TUNE_EPOCHS,
    DISEASE_FINE_TUNE_LAYERS,
    DISEASE_MODEL_PATH,
    IMAGE_SIZE,
    LEAF_MIN_CONFIDENCE,
    LEAF_REFERENCE_PATH,
    MODELS_DIR,
    PLANT_CHECK_PATH,
    PLANT_MIN_PROBABILITY,
    SEED,
)
from agrismart.disease import leaf_check
from agrismart.disease.backbones import BACKBONES, Backbone
from agrismart.disease.compare import compare, evaluate, print_table, top_confusions
from agrismart.disease.dataset import (
    FIELD_REPEAT,
    build_manifest,
    disease_rows,
    field_weights,
    tf_dataset,
)
from agrismart.disease.leaf_check import Verdict
from agrismart.disease.plant_check import PlantCheck, synthetic_non_plants
from agrismart.logging_setup import get_logger

log = get_logger(__name__)
STAGING = MODELS_DIR / "_new"
PREVIOUS_DIR = MODELS_DIR / "previous_v1"


def build_model(backbone: Backbone, num_classes: int):
    import tensorflow as tf

    base = backbone.build()
    base.trainable = False
    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.2),
        tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
    ], name="augment")(inputs)
    x = backbone.preprocess(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def fit(backbone: Backbone, classes: list[str], manifest, epochs: int, fine_tune_epochs: int, batch_size: int):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    train_rows = disease_rows(manifest, "train", repeat_field=True)
    val_rows = disease_rows(manifest, "val")
    train_ds = tf_dataset(train_rows.path, train_rows.label, batch_size=batch_size, shuffle=True)
    val_ds = tf_dataset(val_rows.path, val_rows.label, field_weights(val_rows), batch_size=64)
    counts = np.bincount(train_rows.label, minlength=len(classes))
    class_weight = {i: float(len(train_rows) / (len(classes) * max(c, 1))) for i, c in enumerate(counts)}

    def compile_(lr):
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                      weighted_metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")])

    def stop():
        return tf.keras.callbacks.EarlyStopping(monitor="val_acc", mode="max", patience=3, restore_best_weights=True)

    model, base = build_model(backbone, len(classes))
    # Stage 1 (linear probe): features from the frozen network are computed once, and the classifier head
    # is trained on them in seconds. Starting fine-tuning from a trained head keeps the pretrained features
    # intact and copes better with unfamiliar photos (Kumar et al. 2022, "LP-FT").
    log.info("Stage 1: training the classifier head on frozen %s features", backbone.name)
    pool = next(layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D))
    embedder = tf.keras.Model(model.inputs, pool.output)
    unique_train = disease_rows(manifest, "train")
    f_train = embedder.predict(tf_dataset(unique_train.path, batch_size=64), verbose=0)
    f_val = embedder.predict(tf_dataset(val_rows.path, batch_size=64), verbose=0)
    y_train = unique_train.label.to_numpy()
    w_train = (np.array([class_weight[y] for y in y_train]) *
               np.where(unique_train.source == "plantdoc", FIELD_REPEAT, 1.0)).astype("float32")
    head_in = tf.keras.Input(shape=(f_train.shape[1],))
    head = tf.keras.Model(head_in, model.layers[-1](model.layers[-2](head_in)))
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                 weighted_metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")])
    h1 = head.fit(f_train, y_train, sample_weight=w_train, batch_size=64, epochs=epochs, verbose=0,
                  validation_data=(f_val, val_rows.label.to_numpy(), field_weights(val_rows)),
                  callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_acc", mode="max", patience=5,
                                                              restore_best_weights=True)])
    stage1_acc, stage1_weights = max(h1.history["val_acc"]), model.get_weights()
    history = {"stage1_val_acc": round(stage1_acc, 4), "stage1_epochs": len(h1.history["val_acc"])}
    log.info("Stage 1 validation accuracy: %.4f", stage1_acc)

    if fine_tune_epochs:
        log.info("Stage 2: fine-tuning the top %d layers", DISEASE_FINE_TUNE_LAYERS)
        base.trainable = True
        for layer in base.layers[:-DISEASE_FINE_TUNE_LAYERS]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        compile_(5e-5)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs, class_weight=class_weight,
                       callbacks=[stop()])
        history["stage2_val_acc"] = [round(v, 4) for v in h2.history["val_acc"]]
        if max(h2.history["val_acc"]) < stage1_acc:
            log.info("Fine-tuning didn't help; keeping the stage 1 model")
            model.set_weights(stage1_weights)
    else:
        compile_(1e-3)
    _, val_acc = model.evaluate(val_ds, verbose=0)
    history["val_acc_weighted"] = round(float(val_acc), 4)
    log.info("Validation accuracy (lab and field weighted equally): %.4f", val_acc)
    return model, history


def per_class_recall(y, pred, classes) -> dict[str, float]:
    return {classes[c]: round(float((pred[y == c] == c).mean()), 3) for c in np.unique(y)}


def test_report(probs: np.ndarray, rows, classes: list[str]) -> dict:
    report = {}
    for source, key in (("plantvillage", "lab"), ("plantdoc", "field")):
        mask = (rows.source == source).to_numpy()
        y, p = rows.label.to_numpy()[mask], probs[mask]
        report[key] = evaluate(p, y) | {"top_confusions": top_confusions(y, p.argmax(1), classes, 8),
                                        "per_class_recall": per_class_recall(y, p.argmax(1), classes)}
    return report


def compare_with_previous(new_probs: np.ndarray, rows, classes: list[str]) -> dict | None:
    """Old model vs new model, on the test photos of the classes the old model knew."""
    import tensorflow as tf

    old_model_path, old_classes_path = PREVIOUS_DIR / "disease_model.keras", PREVIOUS_DIR / "disease_classes.json"
    if not (old_model_path.exists() and old_classes_path.exists()):
        return None
    old_classes = json.loads(old_classes_path.read_text())["classes"]
    old = tf.keras.models.load_model(old_model_path)
    out = {"classes": len(old_classes)}
    for source, key in (("plantvillage", "lab"), ("plantdoc", "field")):
        mask = ((rows.source == source) & rows.cls.isin(old_classes)).to_numpy()
        sub = rows[mask]
        old_pred = np.array(old_classes)[old.predict(tf_dataset(sub.path, batch_size=64), verbose=0).argmax(1)]
        new_pred = np.array(classes)[new_probs[mask].argmax(1)]
        out[key] = {"n": int(mask.sum()), "previous_accuracy": round(float((old_pred == sub.cls).mean()), 4),
                    "new_accuracy": round(float((new_pred == sub.cls).mean()), 4)}
    return out


def calibrate(model, classes, manifest, report: dict) -> tuple[dict, np.ndarray, PlantCheck]:
    """Leaf reference, plant check and thresholds. Thresholds come from validation photos only."""
    embedder = leaf_check.make_embedder(model)
    emb = embedder.predict(tf_dataset(manifest.path, batch_size=64), verbose=0)
    synth_train, synth_eval = synthetic_non_plants(300, SEED), synthetic_non_plants(120, SEED + 1)
    emb_synth_train, emb_synth_eval = embedder.predict(synth_train, verbose=0), embedder.predict(synth_eval, verbose=0)
    dense = model.layers[-1]
    w, b = (v.numpy() if hasattr(v, "numpy") else np.asarray(v) for v in dense.weights)

    def probs(e):
        z = e @ w + b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    # Not-a-leaf reference: training leaves only.
    reference = leaf_check.normalize(emb[leaf_check.reference_indices(manifest, classes)]).astype("float16")
    ref32 = reference.astype("float32")

    # "Is this a plant?" check.
    train = (manifest.split == "train").to_numpy()
    is_plant = (manifest.source != "not_plant").to_numpy()
    plant_check = PlantCheck.fit(np.vstack([emb[train], emb_synth_train]),
                                 np.concatenate([is_plant[train], np.zeros(len(emb_synth_train), bool)]))

    def group(split: str, source: str):
        return ((manifest.split == split) & (manifest.source == source)).to_numpy()

    p_plant = plant_check.probability(emb)
    sims = leaf_check.similarities(emb, ref32)
    v_lab, v_field = group("val", "plantvillage"), group("val", "plantdoc")
    plant_thr = float(np.clip(min(PLANT_MIN_PROBABILITY, np.quantile(p_plant[v_lab], 0.01),
                                  np.quantile(p_plant[v_field], 0.03)), 0.15, 0.5))
    reject = float(min(np.quantile(sims[v_lab], 0.005), np.quantile(sims[v_field], 0.02)))
    unsure = float(max(reject, np.quantile(sims[v_field], 0.05)))
    thresholds = {"plant_min_probability": round(plant_thr, 3), "leaf_reject_below": round(reject, 3),
                  "leaf_unsure_below": round(unsure, 3), "min_confidence": LEAF_MIN_CONFIDENCE}
    plant_check = PlantCheck(plant_check.mean, plant_check.scale, plant_check.coef, plant_check.intercept, plant_thr)

    def verdicts(e: np.ndarray, p: np.ndarray, s: np.ndarray) -> dict[str, float]:
        conf = probs(e).max(1)
        out = []
        for pi, si, ci in zip(p, s, conf, strict=True):
            if pi < plant_thr:
                out.append(Verdict.NOT_PLANT.value)
            else:
                out.append(leaf_check.assess(si, ci, thresholds).value)
        vals, counts = np.unique(out, return_counts=True)
        return {v: round(float(c / len(out)), 3) for v, c in zip(vals, counts, strict=True)}

    safety = {}
    for name, mask in (("lab_leaves", group("test", "plantvillage")), ("field_leaves", group("test", "plantdoc")),
                       ("flowers", group("test", "other_plant")), ("everyday_photos", group("test", "not_plant"))):
        safety[name] = {"n": int(mask.sum())} | verdicts(emb[mask], p_plant[mask], sims[mask])
    ps = plant_check.probability(emb_synth_eval)
    ss = leaf_check.similarities(emb_synth_eval, ref32)
    safety["screenshots_documents_noise"] = {"n": len(emb_synth_eval)} | verdicts(emb_synth_eval, ps, ss)
    report["thresholds"], report["safety_check_test"] = thresholds, safety
    log.info("Thresholds: %s", thresholds)
    log.info("Safety checks on test photos: %s", json.dumps(safety))
    return thresholds, reference, plant_check


def train(backbone_name: str | None = None, epochs: int = DISEASE_EPOCHS,
          fine_tune_epochs: int = DISEASE_FINE_TUNE_EPOCHS, batch_size: int = DISEASE_BATCH_SIZE) -> dict:
    import tensorflow as tf

    comparison = None
    if backbone_name is None:
        comparison = compare()
        print_table(comparison)
        backbone_name = comparison["chosen"]
    backbone = BACKBONES[backbone_name]
    classes, manifest = build_manifest()

    model, history = fit(backbone, classes, manifest, epochs, fine_tune_epochs, batch_size)
    test_rows = disease_rows(manifest, "test")
    test_probs = model.predict(tf_dataset(test_rows.path, batch_size=64), verbose=0)
    report = {
        "classes": classes, "backbone": backbone.name, "trained_on": date.today().isoformat(),
        "val_accuracy": history["val_acc_weighted"], "history": history,
        "data": manifest[manifest.label >= 0].groupby(["source", "split"]).size().unstack().to_dict(),
        "test": test_report(test_probs, test_rows, classes),
    }
    if comparison:
        report["chosen_because"] = comparison["reason"]
    log.info("Test accuracy: lab %.4f, field %.4f", report["test"]["lab"]["accuracy"],
             report["test"]["field"]["accuracy"])
    previous = compare_with_previous(test_probs, test_rows, classes)
    if previous:
        report["previous_model"] = previous
        log.info("Against the previous model: %s", previous)

    thresholds, reference, plant_check = calibrate(model, classes, manifest, report)

    STAGING.mkdir(parents=True, exist_ok=True)
    model.save(STAGING / DISEASE_MODEL_PATH.name)
    np.save(STAGING / LEAF_REFERENCE_PATH.name, reference)
    plant_check.save(STAGING / PLANT_CHECK_PATH.name)
    (STAGING / DISEASE_CLASSES_PATH.name).write_text(json.dumps(report, indent=2))
    tf.keras.models.load_model(STAGING / DISEASE_MODEL_PATH.name)  # make sure the saved file loads
    for name in (DISEASE_MODEL_PATH.name, LEAF_REFERENCE_PATH.name, PLANT_CHECK_PATH.name, DISEASE_CLASSES_PATH.name):
        shutil.move(str(STAGING / name), str(MODELS_DIR / name))
    STAGING.rmdir()
    log.info("Saved the new disease model and checks to %s", MODELS_DIR)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", choices=list(BACKBONES), help="skip the comparison and use this network")
    parser.add_argument("--epochs", type=int, default=DISEASE_EPOCHS)
    parser.add_argument("--fine-tune-epochs", type=int, default=DISEASE_FINE_TUNE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DISEASE_BATCH_SIZE)
    args = parser.parse_args()
    train(args.backbone, args.epochs, args.fine_tune_epochs, args.batch_size)
