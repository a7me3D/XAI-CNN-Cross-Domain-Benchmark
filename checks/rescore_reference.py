import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.transform import resize

from model.runtime import setup
from xai.domains import load_domain
from xai.evaluator import Evaluator, informative, to_2d


def main():
    p = argparse.ArgumentParser(description="Selectivity of uninformative X-ray images with real Normal X-rays as baselines")
    p.add_argument("--results", default="results")
    p.add_argument("--data_root", default="data")
    p.add_argument("--refs", type=int, default=5)
    args = p.parse_args()
    out = Path(args.results) / "pneumonia"
    info = json.loads((out / "run_info.json").read_text())
    setup(info["seed"])
    domain = load_domain("pneumonia", args.data_root, "splits", "models")
    grid = domain.model.layers[domain.cfg["cam_layer"]].output.shape[1:3]
    ev = Evaluator(domain.model, {}, tuple(info["value_range"]), domain.clip, domain.cfg["selectivity_patch"], info["seed"])
    sample = pd.read_csv(out / "sample.csv", dtype={"image_id": str})
    per_image = pd.read_csv(out / "per_image.csv", dtype={"image_id": str})
    first = per_image.drop_duplicates("image_id").set_index("image_id")
    pool = first[(first.label == 0) & (first.p_target > 0.9)].index
    refs_id = np.random.default_rng(info["seed"]).choice(pool, args.refs, replace=False)
    refs = domain.load(sample.set_index("image_id").loc[refs_id, "file"].tolist()).astype(np.float32)
    keep = set(first.index[~informative(first)])
    done_path = out / "selectivity_reference.csv"
    rows = pd.read_csv(done_path, dtype={"image_id": str}).to_dict("records") if done_path.exists() else []
    done = {r["image_id"] for r in rows}
    images = domain.load(sample.file.tolist())
    for i, (x, image_id) in enumerate(zip(images, sample.image_id)):
        if image_id not in keep or image_id in done:
            continue
        x = x[None].astype(np.float32)
        target = int(first.loc[image_id, "target"])
        maps = np.load(out / "maps" / f"{image_id}.npz")
        cands = {name: to_2d(maps[name].astype(np.float64)[..., None]) for name in info["methods"]}
        cands["RandomCAM"] = resize(np.random.default_rng(20_000 + i).random(grid), x.shape[1:3], order=1)
        base = float(np.mean([ev.score(r[None], target)[0] for r in refs]))
        for j, (name, m) in enumerate(cands.items()):
            per_ref = []
            for ref in refs:
                rng = np.random.default_rng(info["seed"] + 1000 * i + j)
                rng.random(m.size)
                per_ref.append(ev.selectivity(x, m, target, rng, [ref]))
            rows.append({"image_id": image_id, "method": name, "constant_map": bool(m.max() == m.min()),
                         "reference_score": base, "selectivity": float(np.mean(per_ref)),
                         **{f"selectivity_ref{k}": v for k, v in enumerate(per_ref)}})
        pd.DataFrame(rows).to_csv(done_path, index=False)
        print(f"[{i + 1}/{len(images)}] {image_id}", flush=True)
    (out / "selectivity_reference_refs.json").write_text(json.dumps(list(map(str, refs_id))))


if __name__ == "__main__":
    main()
