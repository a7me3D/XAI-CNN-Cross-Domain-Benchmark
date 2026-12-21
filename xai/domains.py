import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import DOMAINS
from .explainers import predict
from .visualization import prepare_rgb_image


def _leaf(data_root, splits, models):
    from model.loaders.leaf_disease import load_images, read_split
    data_dir = os.path.join(data_root, "PlantVillage")
    train, _, test = read_split(os.path.join(splits, "leaf_split.csv"))
    classes = sorted(train["Disease Type"].unique())
    index = {c: i for i, c in enumerate(classes)}
    return SimpleNamespace(
        model=tf.keras.models.load_model(os.path.join(models, "leaf.keras")), classes=classes,
        train=(train.File.tolist(), train["Disease Type"].map(index).to_numpy()),
        test=(test.File.tolist(), test["Disease Type"].map(index).to_numpy()),
        load=lambda files: load_images(data_dir, files), value_range=(0.0, 1.0), clip=True,
        to_rgb=lambda img: np.clip(img, 0, 1))


def _pneumonia(data_root, splits, models):
    from model.loaders.pneumonia import CLASSES, load_images, read_split
    data_dir = os.path.join(data_root, "chest_xray")
    train, _, test = read_split(os.path.join(splits, "pneumonia_split.csv"))
    return SimpleNamespace(
        model=tf.keras.models.load_model(os.path.join(models, "pneumonia.keras")), classes=CLASSES,
        train=(train.file.tolist(), train.label.to_numpy()), test=(test.file.tolist(), test.label.to_numpy()),
        load=lambda files: load_images(data_dir, files), value_range=(0.0, 255.0), clip=True,
        to_rgb=lambda img: prepare_rgb_image(img) / 255.0)


def _eurosat(data_root, splits, models):
    from model.cnn import Float32L2, build_eurosat_model
    from model.loaders.eurosat import load_images, train_stats
    data_dir = os.path.join(data_root, "EuroSATallBands")
    means, stds = train_stats(data_dir, os.path.join(splits, "eurosat_train_stats.json"))
    with open(os.path.join(data_dir, "label_map.json")) as f:
        label_map = json.load(f)
    classes = sorted(label_map, key=label_map.get)
    saved = tf.keras.models.load_model(os.path.join(models, "eurosat.keras"), custom_objects={"Float32L2": Float32L2})
    model = build_eurosat_model((64, 64, 13), len(classes))
    model.set_weights(saved.get_weights())
    train, test = (pd.read_csv(os.path.join(data_dir, f"{s}.csv")) for s in ["train", "test"])
    return SimpleNamespace(
        model=model, classes=classes,
        train=(train.Filename.tolist(), train.ClassName.map(label_map).to_numpy()),
        test=(test.Filename.tolist(), test.ClassName.map(label_map).to_numpy()),
        load=lambda files: load_images(data_dir, files, means, stds), value_range=None, clip=False,
        to_rgb=lambda img: prepare_rgb_image(img, bands_to_show=[3, 2, 1]) / 255.0)


def load_domain(name, data_root="data", splits="splits", models="models"):
    domain = {"leaf": _leaf, "pneumonia": _pneumonia, "eurosat": _eurosat}[name](data_root, splits, models)
    domain.name, domain.cfg = name, DOMAINS[name]
    return domain


def predicted_labels(model, images):
    p = predict(model, images.astype(np.float32))
    return (p[:, 0] > 0.5).astype(int) if p.shape[-1] == 1 else p.argmax(axis=1)


def evaluation_sample(domain, per_class, seed=42, chunk=256):
    files, labels = domain.test
    preds = np.concatenate([predicted_labels(domain.model, domain.load(files[i:i + chunk]))
                            for i in range(0, len(files), chunk)])
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(len(domain.classes)):
        candidates = np.flatnonzero((labels == c) & (preds == c))
        chosen.extend(rng.choice(candidates, min(per_class, len(candidates)), replace=False).tolist())
    chosen = sorted(chosen)
    accuracy = float((preds == labels).mean())
    return [files[i] for i in chosen], labels[chosen], accuracy


def background_sample(domain, size, seed=42):
    files, labels = domain.train
    rng = np.random.default_rng(seed)
    per_class = -(-size // len(domain.classes))
    idx = np.concatenate([rng.choice(np.flatnonzero(labels == c), per_class, replace=False)
                          for c in range(len(domain.classes))])
    idx = np.sort(rng.permutation(idx)[:size])
    background = domain.load([files[i] for i in idx]).astype(np.float32)
    if domain.value_range is None:
        domain.value_range = tuple(np.percentile(background, [0.5, 99.5]).tolist())
    return background
