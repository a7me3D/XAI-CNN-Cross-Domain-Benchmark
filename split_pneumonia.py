import argparse
import glob
import os
import re

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Patient-level stratified split of the chest X-ray release")
    p.add_argument("--data_dir", default="data/chest_xray")
    p.add_argument("--out", default="splits/pneumonia_split.csv")
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def patient(f):
    n = f.split("/")[-1]
    return (re.match(r"(person\d+)_", n) or re.match(r"((?:NORMAL2-)?IM-\d+)", n)).group(1)


def take(groups, sizes, share, rng):
    order = rng.permutation(groups)
    target, total, picked = share * sizes[order].sum(), 0, []
    for g in order:
        if total >= target:
            break
        picked.append(g)
        total += sizes[g]
    return set(picked)


def split(df, test, val, seed):
    rng = np.random.default_rng(seed)
    df = df.assign(patient=df.file.map(patient), split="train")
    for label in sorted(df.label.unique()):
        sizes = df[df.label == label].groupby("patient").size()
        t = take(sizes.index.to_numpy(), sizes, test, rng)
        rest = sizes.drop(list(t))
        v = take(rest.index.to_numpy(), rest, val, rng)
        df.loc[df.patient.isin(t), "split"] = "test"
        df.loc[df.patient.isin(v), "split"] = "val"
    assert df.groupby("patient").split.nunique().max() == 1
    return df


def main():
    args = parse_args()
    files = sorted(os.path.relpath(f, args.data_dir).replace(os.sep, "/")
                   for f in glob.glob(os.path.join(args.data_dir, "*", "*", "*.jpeg")))
    df = pd.DataFrame({"file": files, "label": [int(f.split("/")[1] == "PNEUMONIA") for f in files]})
    df = split(df, args.test, args.val, args.seed)
    df[["split", "file", "label"]].to_csv(args.out, index=False)
    print(df.groupby(["split", "label"]).agg(images=("file", "size"), patients=("patient", "nunique")).to_string())


if __name__ == "__main__":
    main()
