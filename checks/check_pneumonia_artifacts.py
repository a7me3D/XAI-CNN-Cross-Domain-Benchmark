import re

import numpy as np
import pandas as pd
import tensorflow as tf
from skimage.transform import resize

from model.runtime import setup
from xai.domains import load_domain, predicted_labels
from xai.explainers import predict


def patient(f):
    n = f.split("/")[-1]
    return (re.match(r"(person\d+_(?:bacteria|virus))_", n) or re.match(r"((?:NORMAL2-)?IM-\d+)", n)).group(1)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def patient_overlap(d):
    split = pd.read_csv("splits/pneumonia_split.csv")
    split["patient"] = split.file.map(patient)
    test = split[split.split == "test"].copy()
    test["seen"] = test.patient.isin(set(split[split.split != "test"].patient))
    files = test.file.tolist()
    pred = np.concatenate([predicted_labels(d.model, d.load(files[i:i + 128])) for i in range(0, len(files), 128)])
    test["ok"] = pred == test.label.to_numpy()
    print(f"test images from seen patients: {test.seen.sum()}/{len(test)} ({test.seen.mean():.1%})")
    print(test.groupby("seen").ok.agg(["mean", "size"]).round(4).to_string())


def baselines(d, x):
    shape = (1,) + x.shape[1:]
    files, labels = d.train
    rng = np.random.default_rng(0)
    idx = rng.choice(len(files), 600, replace=False)
    normal = d.load([files[i] for i in idx if labels[i] == 0]).astype(np.float32).mean(0, keepdims=True)
    refs = {"black": np.zeros(shape), "gray": np.full(shape, 128.0), "white": np.full(shape, 255.0),
            "noise": rng.uniform(0, 255, shape), "mean Normal": normal}
    for k, v in refs.items():
        print(f"{k:12s} P(Pneumonia) = {predict(d.model, v.astype(np.float32))[0, 0]:.3f}")


def border(d, x, p):
    for name, cols in {"left": slice(0, 30), "centre": slice(100, 130), "right": slice(-30, None)}.items():
        z = x.copy()
        z[:, :, cols] = x[:, :, ::-1][:, :, cols]
        q = predict(d.model, z)[:, 0]
        print(f"{name:6s} 30 columns mirrored: {((q > 0.5) != (p > 0.5)).sum()}/{len(p)} predictions flip")


def corners(d, x, p, y):
    lp = logit(p)
    print(f"mean Pneumonia logit {lp[y == 1].mean():.2f}")
    regions = {"top-left": (slice(0, 40), slice(0, 40)), "top-right": (slice(0, 40), slice(-40, None)),
               "centre": (slice(100, 140), slice(100, 140)), "left lung": (slice(80, 120), slice(50, 90))}
    for name, (r, c) in regions.items():
        z = x.copy()
        z[:, r, c] = np.median(x[:, r, c], axis=(1, 2), keepdims=True)
        dz = logit(predict(d.model, z)[:, 0]) - lp
        print(f"{name:10s} 40 x 40 median fill, mean logit change on Pneumonia images {dz[y == 1].mean():+.2f}")


def scorecam(d, x, y):
    act = tf.keras.Model(d.model.inputs, d.model.layers[d.cfg["cam_layer"]].output)
    for label in (0, 1):
        shares = []
        for img in x[y == label][:10]:
            a = act(img[None]).numpy()[0]
            a = resize(a, img.shape[:2] + (a.shape[-1],), order=1)
            a = a[..., a.max((0, 1)) > 0]
            a = (a - a.min((0, 1))) / (np.ptp(a, (0, 1)) + 1e-9)
            shares.append((predict(d.model, img[None] * a.transpose(2, 0, 1)[..., None])[:, 0] > 0.5).mean())
        print(f"label {label}: share of Score-CAM masked inputs classified Pneumonia {np.mean(shares):.2f}")


def main():
    setup(42)
    d = load_domain("pneumonia", "data", "splits", "models")
    sample = pd.read_csv("results/pneumonia/sample.csv")
    x = d.load(sample.file.tolist()).astype(np.float32)
    y = sample.label.to_numpy()
    p = predict(d.model, x)[:, 0]
    patient_overlap(d)
    baselines(d, x)
    border(d, x, p)
    corners(d, x, p, y)
    scorecam(d, x, y)


if __name__ == "__main__":
    main()
