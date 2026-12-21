import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.transform import resize

from model.runtime import setup
from xai.domains import load_domain
from xai.evaluator import Evaluator, to_2d


def main():
    p = argparse.ArgumentParser(description="X-ray removal metrics with real Normal X-rays as the baseline")
    p.add_argument("--results", default="results")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--refs", type=int, default=2)
    p.add_argument("--methods", nargs="+", default=["GradCAM", "GradCAM++", "SmoothGrad", "LRP-Epsilon", "Random"])
    args = p.parse_args()
    out = Path(args.results) / "pneumonia"
    info = json.loads((out / "run_info.json").read_text())
    setup(info["seed"])
    domain = load_domain("pneumonia", "data", "splits", "models")
    grid = domain.model.layers[domain.cfg["cam_layer"]].output.shape[1:3]
    ev = Evaluator(domain.model, {}, tuple(info["value_range"]), domain.clip, domain.cfg["selectivity_patch"], info["seed"])
    per_image = pd.read_csv(out / "per_image.csv", dtype={"image_id": str})
    sample = pd.read_csv(out / "sample.csv", dtype={"image_id": str})
    first = per_image.drop_duplicates("image_id").set_index("image_id")
    normals = first[(first.label == 0) & (first.p_target > 0.9)].index[:args.refs]
    refs = domain.load(sample.set_index("image_id").loc[normals, "file"].tolist()).astype(np.float32)
    print("reference P(Normal):", [round(float(ev.score(r[None], 0)[0]), 3) for r in refs])
    pneu = first[first.label == 1].index[:args.n]
    files = sample.set_index("image_id").loc[pneu, "file"].tolist()
    rows = []
    for k, (x, image_id) in enumerate(zip(domain.load(files), pneu)):
        x = x[None].astype(np.float32)
        maps = np.load(out / "maps" / f"{image_id}.npz")
        rng0 = np.random.default_rng(20_000 + k)
        cands = {name: to_2d(maps[name].astype(np.float64)[..., None]) for name in args.methods}
        cands["RandomCAM"] = resize(rng0.random(grid), x.shape[1:3], order=1)
        p0 = float(ev.score(x, 1)[0])
        for r_i, ref in enumerate(refs):
            ref = ref[None]
            base = float(ev.score(ref, 1)[0])
            for name, m in cands.items():
                rows.append({"image_id": image_id, "ref": r_i, "method": name, "p_target": p0, "baseline_score": base,
                             "faithfulness": faithfulness(ev, x, ref, m, np.random.default_rng(k)),
                             "selectivity": selectivity(ev, x, ref, m, np.random.default_rng(k))})
        print(f"[{k + 1}/{len(pneu)}] {image_id}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "reference_baseline_check.csv", index=False)
    print(res.groupby("method")[["faithfulness", "selectivity", "baseline_score"]].mean().round(3).to_string())


def faithfulness(ev, x, ref, m, rng):
    from xai.config import EVALUATION
    from xai.evaluator import ranking
    _, H, W, C = x.shape
    order = ranking(m, rng)
    fractions = np.linspace(0, 1, EVALUATION["insertion_steps"])
    batch = np.repeat(ref.reshape(1, H * W, C), len(fractions), axis=0).copy()
    flat = x.reshape(H * W, C)
    for k, f in enumerate(fractions):
        top = order[:int(f * H * W)]
        batch[k, top] = flat[top]
    residual = ev.score(x, 1)[0] - ev.score(batch.reshape(-1, H, W, C), 1)
    return float(np.trapezoid(residual, fractions))


def selectivity(ev, x, ref, m, rng):
    from xai.evaluator import ranking
    _, H, W, _ = x.shape
    P = ev.patch
    gh, gw = -(-H // P), -(-W // P)
    padded = np.zeros((gh * P, gw * P))
    padded[:H, :W] = m
    valid = np.zeros_like(padded)
    valid[:H, :W] = 1
    order = ranking(padded.reshape(gh, P, gw, P).sum(axis=(1, 3)) / valid.reshape(gh, P, gw, P).sum(axis=(1, 3)), rng)

    def curve(o):
        batch = np.repeat(x, len(o) + 1, axis=0)
        for k, idx in enumerate(o, start=1):
            i, j = divmod(int(idx), gw)
            batch[k:, i * P:(i + 1) * P, j * P:(j + 1) * P, :] = ref[:, i * P:(i + 1) * P, j * P:(j + 1) * P, :]
        return ev.score(batch, 1)
    morf, lerf = curve(order), curve(order[::-1])
    return float(np.mean(lerf[1:] - morf[1:]) / max(morf[0], 1e-9))


if __name__ == "__main__":
    main()
