import re
from pathlib import Path

import pandas as pd

from analysis import analyse, with_reference, with_reference_selectivity
from xai.config import METRICS


def patient(name):
    n = name.split("/")[-1]
    m = re.match(r"(person\d+_(?:bacteria|virus))_", n)
    return m.group(1) if m else re.match(r"((?:NORMAL2-)?IM-\d+)", n).group(1)


def main():
    assert patient("person100_bacteria_475") != patient("person100_virus_2897")
    assert patient("test/NORMAL/IM-0001-0002.jpeg") == patient("IM-0001-0001") == "IM-0001"
    assert patient("NORMAL2-IM-0012-0001") == "NORMAL2-IM-0012"
    split = pd.read_csv("splits/pneumonia_split.csv").assign(p=lambda d: d.file.map(patient))
    assert split.groupby("p").split.nunique().max() == 1

    d = "results/pneumonia/"
    per_image = with_reference_selectivity(pd.read_csv(d + "per_image.csv", dtype={"image_id": str}), Path(d + "selectivity_reference.csv"))
    per_image = with_reference(per_image[per_image.method != "RandomCAM"], Path(d + "smooth_random.csv"))
    ids = per_image.drop_duplicates("image_id")[["image_id", "label"]].assign(p=lambda x: x.image_id.map(patient))
    print("evaluated images:", len(ids), "patients:", ids.p.nunique(), ids.groupby("label").p.nunique().to_dict())
    keep = set(ids.sort_values("image_id").drop_duplicates("p").image_id)
    one = per_image[per_image.image_id.isin(keep)]
    for m in METRICS + ["robustness_pooled"]:
        full, sub = analyse(per_image, m)[0], analyse(one, m)[0]
        full = full[~full.method.isin(["Random", "RandomCAM"])]
        sub = sub[~sub.method.isin(["Random", "RandomCAM"])]
        r = full.set_index("method").mean_rank.corr(sub.set_index("method").mean_rank, method="spearman")
        print(f"{m:18s} images {full.n_images.iloc[0]}->{sub.n_images.iloc[0]}  lead {full.method.iloc[0]} / {sub.method.iloc[0]}  Spearman {r:.3f}")


if __name__ == "__main__":
    main()
