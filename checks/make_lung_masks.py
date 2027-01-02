import os
import sys

import numpy as np
import pandas as pd

from model.loaders.pneumonia import load_images

OUT = "data/chest_xray_lungmasks"


def main():
    sample = pd.read_csv("results/pneumonia/sample.csv")
    images = load_images("data/chest_xray", sample.file.tolist())
    for k in [m for m in sys.modules if m == "model" or m.startswith("model.")]:
        del sys.modules[k]
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.getcwd()]
    import torch
    import torchxrayvision as xrv

    os.makedirs(OUT, exist_ok=True)
    model = xrv.baseline_models.chestx_det.PSPNet().eval()
    keep = {k: model.targets.index(k) for k in ["Left Lung", "Right Lung", "Heart", "Mediastinum"]}
    for image_id, x in zip(sample.image_id, images):
        t = torch.tensor((x[..., 0].astype(np.float64) / 255 * 2048 - 1024).tolist(), dtype=torch.float32)[None, None]
        with torch.no_grad():
            y = torch.sigmoid(model(t))
            y = torch.nn.functional.interpolate(y, size=x.shape[:2], mode="bilinear")[0]
        masks = {k.lower().replace(" ", "_"): np.array((y[i] > 0.5).tolist()) for k, i in keep.items()}
        np.savez_compressed(f"{OUT}/{image_id}.npz", **masks)
    print("saved", len(sample))


if __name__ == "__main__":
    main()
