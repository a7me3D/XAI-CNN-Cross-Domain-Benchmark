import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage.filters import sobel, threshold_otsu
from skimage.metrics import structural_similarity
from PIL import Image

from model.runtime import setup
from xai.config import EXPLAINER
from xai.domains import background_sample, load_domain
from xai.evaluator import Evaluator, normalize, to_2d
from xai.explainers import build_explainers
from checks.check_leaf_localisation import leaf_mask
from checks.check_reference_baseline import selectivity as ref_selectivity

FAST = ["Saliency", "SmoothGrad", "GradCAM", "GradCAM++", "IntegratedGradients", "SHAP", "Occlusion",
        "LRP-Basic", "LRP-Epsilon", "LRP-Gamma", "LRP-AlphaBeta", "Random"]


def largest(m):
    lab, n = ndi.label(m)
    if not n:
        return m
    return lab == np.bincount(lab.ravel())[1:].argmax() + 1


def body_mask(img):
    g = ndi.gaussian_filter(img, 3)
    body = largest(ndi.binary_fill_holes(ndi.binary_closing(g > threshold_otsu(g), iterations=3)))
    return ndi.binary_erosion(body, iterations=4)


TOP = {"pneumonia": 0.95, "leaf": 0.90, "eurosat": 0.95}


def top_share(m, region, q):
    top = m >= np.quantile(m, q)
    return (top & region).sum() / top.sum()


def region_masks(domain, name, x, image_id):
    if name == "pneumonia":
        img = x[..., 0].astype(np.float64)
        strip, corner = np.zeros(img.shape, bool), np.zeros(img.shape, bool)
        strip[:, :30] = True
        corner[:60, :60] = corner[:60, -60:] = True
        reg = {"body": body_mask(img), "left_strip": strip, "top_corners": corner}
        lung_file = f"data/chest_xray_lungmasks/{image_id}.npz"
        if os.path.exists(lung_file):
            z = np.load(lung_file)
            reg["lungs"] = z["left_lung"] | z["right_lung"]
            reg["heart_mediastinum"] = (z["heart"] | z["mediastinum"]) & ~reg["lungs"]
        return img, reg
    img = domain.to_rgb(x).mean(-1)
    if name != "leaf":
        return img, {}
    reg = {"leaf": leaf_mask(domain.to_rgb(x))}
    seg_file = f"data/PlantVillage_segmented/{image_id}.jpg"
    if os.path.exists(seg_file):
        seg = np.asarray(Image.open(seg_file).convert("L").resize(img.shape[::-1], Image.NEAREST))
        reg["leaf_official"] = ndi.binary_fill_holes(ndi.binary_opening(seg > 10, iterations=1))
    return img, reg


def regions(domain, name, sample, images, maps_dir):
    rows = []
    for x, (image_id, label) in zip(images, sample[["image_id", "label"]].itertuples(index=False)):
        img, reg = region_masks(domain, name, x, image_id)
        edge = sobel(img)
        maps = np.load(f"{maps_dir}/{image_id}.npz")
        base = {"image_id": image_id, "label": label}
        rows.append({**base, "method": "_area", "edge_rho": 1.0, **{k: r.mean() for k, r in reg.items()}})
        for method in maps.files:
            m = normalize(to_2d(maps[method]))
            if m.max() == 0:
                continue
            row = {**base, "method": method, "edge_rho": spearmanr(m.ravel(), edge.ravel())[0]}
            for k, r in reg.items():
                row[k] = top_share(m, r, TOP[name])
                row[f"peak_in_{k}"] = float(r.flat[m.argmax()])
            rows.append(row)
    return pd.DataFrame(rows)


def randomize(model, n_top, seed):
    m = tf.keras.models.clone_model(model)
    m.set_weights(model.get_weights())
    rng = np.random.default_rng(seed)
    layers = [l for l in m.layers if l.weights and l.__class__.__name__ in ("Conv2D", "Dense")][::-1][:n_top]
    for l in layers:
        for w in l.weights:
            v = w.numpy()
            w.assign(rng.normal(0, v.std() or 0.05, v.shape).astype(v.dtype))
    return m


def scorer(domain, name, sample, sel_mask):
    info = json.load(open(f"results/{name}/run_info.json"))
    ev = Evaluator(domain.model, {}, tuple(info["value_range"]), domain.clip, domain.cfg["selectivity_patch"], 42)
    refs = None
    if name == "pneumonia":
        ids = json.load(open("results/pneumonia/selectivity_reference_refs.json"))
        refs = domain.load(sample.set_index("image_id").loc[ids, "file"].tolist()).astype(np.float32)

    def score(i, x, t, m, seed):
        rng = np.random.default_rng(seed)
        row = {"p_target": float(ev.score(x, t)[0]), "baseline_score": float(ev.score(np.zeros_like(x), t)[0]),
               "constant": bool(m.max() == m.min()), "faithfulness": ev.faithfulness(x, m, t, rng)}
        if sel_mask[i]:
            row["selectivity"] = (np.mean([ref_selectivity(ev, x, r[None], m, np.random.default_rng(seed)) for r in refs])
                                  if refs is not None and t == 1 else ev.selectivity(x, m, t, rng))
        return row
    return score


def cascade(domain, images, labels, background, methods, seed, regs=None, q=0.9, score=None, only_all=False):
    ref = build_explainers(domain.model, domain.cfg, background, domain.to_rgb, methods)
    stages = {"all": 6} if only_all else {"head": 2, "head+block4": 3, "all": 6}
    rows = []
    orig = {}
    regs = regs or [{}] * len(images)

    def shares(i, m):
        return {k: top_share(m, r, q) if m.max() > 0 else np.nan for k, r in regs[i].items()}
    for i, (x, t) in enumerate(zip(images, labels)):
        x = x[None].astype(np.float32)
        for j, (name, fn) in enumerate(ref.items()):
            rerun = normalize(to_2d(fn(x, int(t), seed + 1000 * i + j + 7)))
            raw = to_2d(fn(x, int(t), seed + 1000 * i + j))
            orig[i, name] = normalize(raw)
            rows.append({"stage": "trained", "image": i, "method": name, "rho": 1.0, "ssim": 1.0,
                         **shares(i, orig[i, name]), **(score(i, x, int(t), raw, seed + 1000 * i + j) if score else {})})
            rows.append({"stage": "same model, new seed", "image": i, "method": name,
                         "rho": spearmanr(orig[i, name].ravel(), rerun.ravel())[0],
                         "ssim": structural_similarity(orig[i, name], rerun, data_range=1.0)})
    for stage, k in stages.items():
        model = randomize(domain.model, k, seed + k)
        ex = build_explainers(model, domain.cfg, background, domain.to_rgb, methods)
        for i, (x, t) in enumerate(zip(images, labels)):
            x = x[None].astype(np.float32)
            for j, (name, fn) in enumerate(ex.items()):
                raw = to_2d(fn(x, int(t), seed + 1000 * i + j))
                r = normalize(raw)
                rho = spearmanr(orig[i, name].ravel(), r.ravel())[0] if r.max() > 0 else np.nan
                metrics = score(i, x, int(t), raw, seed + 1000 * i + j) if score and stage == "all" else {}
                rows.append({"stage": stage, "image": i, "method": name, "rho": rho,
                             "ssim": structural_similarity(orig[i, name], r, data_range=1.0), **shares(i, r), **metrics})
        print(stage, "done", flush=True)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="pneumonia", choices=list(TOP))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--skip_randomization", action="store_true")
    p.add_argument("--sel_n", type=int, default=20)
    p.add_argument("--methods", nargs="+", default=FAST)
    p.add_argument("--only_all", action="store_true")
    p.add_argument("--out_name", default="model_randomization.csv")
    args = p.parse_args()
    setup(42)
    out = f"results/{args.domain}"
    domain = load_domain(args.domain)
    sample = pd.read_csv(f"{out}/sample.csv", dtype={"image_id": str})
    images = domain.load(sample.file.tolist())

    reg = regions(domain, args.domain, sample, images, f"{out}/maps")
    reg.to_csv(f"{out}/map_regions.csv", index=False)
    print(f"share of top-{100 - TOP[args.domain] * 100:.0f}% pixels per region (row _area = share of image), "
          "peak pixel inside the region, Spearman with Sobel edges")
    print(reg.drop(columns=["image_id", "label"]).groupby("method").mean().round(3).to_string(), flush=True)
    if args.skip_randomization:
        return

    labels = sample.label.to_numpy()
    idx = (np.concatenate([np.flatnonzero(labels == c)[:args.n // 2] for c in (0, 1)]) if args.domain == "pneumonia"
           else np.arange(args.n))
    background = background_sample(domain, EXPLAINER["shap_background"], 42)
    regs = [region_masks(domain, args.domain, x, i)[1] for x, i in zip(images[idx], sample.image_id.to_numpy()[idx])]
    sel_mask = (np.tile(np.arange(len(idx) // 2), 2) < args.sel_n // 2 if args.domain == "pneumonia"
                else np.arange(len(idx)) < args.sel_n)
    score = scorer(domain, args.domain, sample, sel_mask)
    cas = cascade(domain, images[idx], labels[idx], background, args.methods, 42, regs, TOP[args.domain], score, args.only_all)
    cas.to_csv(f"{out}/{args.out_name}", index=False)
    print("model randomization: similarity to the trained-model map (low = method depends on the model)")
    print("Spearman\n" + cas.pivot_table(index="method", columns="stage", values="rho").round(2).to_string())
    print("SSIM\n" + cas.pivot_table(index="method", columns="stage", values="ssim").round(2).to_string())
    print("metrics of the trained-model map and the randomized-network map, both scored on the trained model")
    print(cas[cas.stage.isin(["trained", "all"])].pivot_table(index="method", columns="stage",
                                                              values=[c for c in ("faithfulness", "selectivity") if cas[c].notna().any()]).round(3).to_string())
    for k in regs[0]:
        print(f"share of top pixels in {k}, trained vs randomized network\n"
              + cas.pivot_table(index="method", columns="stage", values=k).round(2).to_string())


if __name__ == "__main__":
    main()
