import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.transform import resize

from model.runtime import setup
from xai.domains import load_domain
from xai.evaluator import Evaluator, informative


def main():
    p = argparse.ArgumentParser(description="Faithfulness and selectivity of random maps on the CAM grid")
    p.add_argument("--domain", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--n", type=int, default=40)
    args = p.parse_args()
    out = Path(args.results) / args.domain
    info = json.loads((out / "run_info.json").read_text())
    setup(info["seed"])
    domain = load_domain(args.domain, "data", "splits", "models")
    grid = domain.model.layers[domain.cfg["cam_layer"]].output.shape[1:3]
    ev = Evaluator(domain.model, {}, tuple(info["value_range"]), domain.clip, domain.cfg["selectivity_patch"], info["seed"])
    per_image = pd.read_csv(out / "per_image.csv", dtype={"image_id": str})
    sample = pd.read_csv(out / "sample.csv", dtype={"image_id": str})
    ids = per_image[informative(per_image)].image_id.unique()[:args.n]
    files = sample.set_index("image_id").loc[ids, "file"].tolist()
    rows = []
    for k, (x, image_id) in enumerate(zip(domain.load(files), ids)):
        x = x[None].astype(np.float32)
        target = int(per_image[per_image.image_id == image_id].target.iloc[0])
        rng = np.random.default_rng(10_000 + k)
        m = resize(rng.random(grid), x.shape[1:3], order=1)
        rows.append({"image_id": image_id, "faithfulness": ev.faithfulness(x, m, target, rng),
                     "selectivity": ev.selectivity(x, m, target, rng)})
        print(f"[{k + 1}/{len(ids)}] {rows[-1]}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "smooth_random.csv", index=False)
    ref = per_image[per_image.image_id.isin(ids)].pivot(index="image_id", columns="method", values=["faithfulness", "selectivity"])
    print(f"grid {tuple(grid)}")
    print(res[["faithfulness", "selectivity"]].mean().round(3).to_string())
    print(ref.mean().unstack(0).round(3).to_string())


if __name__ == "__main__":
    main()
