import argparse
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis import NAMES
from xai.domains import load_domain
from xai.visualization import example_figure, save_attribution_maps


def pick(sample, domain_name, n, seed):
    rng = np.random.default_rng(seed)
    if domain_name == "pneumonia":
        return pd.concat([g.iloc[rng.permutation(len(g))[:n // 2]] for _, g in sample.groupby("label")])
    labels = rng.permutation(sample.label.unique())[:n]
    return pd.concat([sample[sample.label == lab].iloc[[rng.integers((sample.label == lab).sum())]] for lab in sorted(labels)])


def main():
    p = argparse.ArgumentParser(description="Qualitative figures from the stored maps")
    p.add_argument("--domain", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--all", action="store_true", help="Also save one grid per evaluated image")
    args = p.parse_args()
    out = Path(args.results) / args.domain
    domain = load_domain(args.domain, "data", "splits", "models")
    sample = pd.read_csv(out / "sample.csv", dtype={"image_id": str})
    methods = [m for m in np.load(out / "maps" / f"{sample.image_id[0]}.npz").files if m != "Random"]
    chosen = pick(sample, args.domain, args.n, args.seed)
    images = domain.load(chosen.file.tolist())
    gray = args.domain == "pneumonia"
    rows = [(textwrap.fill(" ".join(domain.classes[lab].replace("_", " ").split()), 16),
             img[..., 0] if gray else domain.to_rgb(img),
             np.load(out / "maps" / f"{iid}.npz")) for lab, img, iid in zip(chosen.label, images, chosen.image_id)]
    fig = example_figure(rows, methods, NAMES, "gray" if gray else None)
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "examples.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "figures" / "examples.pdf", bbox_inches="tight")
    plt.close(fig)
    chosen.to_csv(out / "figures" / "examples.csv", index=False)
    if args.all:
        to_display = (lambda img: img[..., 0]) if gray else domain.to_rgb
        save_attribution_maps(out / "maps", sample, domain.classes, domain.load, to_display, out / "figures" / "per_image")


if __name__ == "__main__":
    main()
