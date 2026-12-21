import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
from skimage.color import rgb2hsv

from xai.domains import load_domain


def leaf_mask(x):
    hsv = rgb2hsv(np.clip(x, 0, 1))
    m = ndi.binary_fill_holes(ndi.binary_closing((hsv[..., 1] > 0.25) & (hsv[..., 2] > 0.08), iterations=2))
    lab, n = ndi.label(m)
    return lab == np.bincount(lab.ravel())[1:].argmax() + 1 if n else m


def main():
    domain = load_domain("leaf", "data", "splits", "models")
    sample = pd.read_csv("results/leaf/sample.csv", dtype={"image_id": str})
    rows = []
    for x, image_id in zip(domain.load(sample.file.tolist()), sample.image_id):
        leaf = leaf_mask(x)
        maps = np.load(f"results/leaf/maps/{image_id}.npz")
        row = {"image_id": image_id, "leaf_area": leaf.mean()}
        for m in maps.files:
            a = np.abs(maps[m].astype(float))
            top = a >= np.quantile(a, 0.9)
            row[m] = (top & leaf).sum() / max(top.sum(), 1)
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv("results/leaf/on_leaf_share.csv", index=False)
    methods = [c for c in res if c not in ("image_id", "leaf_area")]
    out = pd.DataFrame({"share": res[methods].mean(),
                        "p_vs_random": [1.0 if m == "Random" else wilcoxon(res[m], res.Random).pvalue for m in methods]})
    print(f"leaf area {res.leaf_area.mean():.2f}")
    print(out.sort_values("share", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
