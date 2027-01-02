import pandas as pd

REGION = {"leaf": "leaf_official", "pneumonia": "lungs"}
ORDER = ["Random", "Saliency", "SmoothGrad", "GradCAM", "GradCAM++", "ScoreCAM", "IntegratedGradients", "SHAP", "LIME",
         "Occlusion", "LRP-Basic", "LRP-Epsilon", "LRP-Gamma", "LRP-AlphaBeta"]
SLOW = ["LIME", "ScoreCAM"]


def object_check(d):
    col = REGION[d]
    fast = pd.read_csv(f"results/{d}/model_randomization.csv")
    slow = pd.read_csv(f"results/{d}/model_randomization_lime_scorecam.csv")
    sample = pd.read_csv(f"results/{d}/sample.csv", dtype={"image_id": str})
    regions = pd.read_csv(f"results/{d}/map_regions.csv", dtype={"image_id": str})
    ids = regions.image_id.drop_duplicates().tolist()
    rows = [fast[(fast.stage == "trained") & ~fast.method.isin(SLOW)].assign(network="trained"),
            fast[(fast.stage == "all") & ~fast.method.isin(SLOW + ["Random"])].assign(network="random"),
            slow[slow.stage == "all"].assign(network="random")]
    out = pd.concat(rows)[["image", "method", "network", col]].rename(columns={col: "object_share"})
    out["image_id"] = out.image.map(dict(enumerate(ids)))
    trained_slow = regions[regions.method.isin(SLOW)][["image_id", "method", col]].rename(columns={col: "object_share"})
    out = pd.concat([out.drop(columns="image"), trained_slow.assign(network="trained")])
    assert out.image_id.notna().all() and set(out.image_id) <= set(sample.image_id)
    return out[["image_id", "method", "network", "object_share"]]


def main():
    cols = {}
    for d in REGION:
        c = object_check(d)
        c.to_csv(f"results/{d}/object_check.csv", index=False)
        m = c.groupby(["method", "network"]).object_share.mean().unstack()
        for net, name in (("trained", "trained"), ("random", "random network")):
            cols[f"{d}, {name}"] = m.get(net)
    t = pd.DataFrame(cols).reindex(ORDER).map(lambda v: "blank" if pd.isna(v) else f"{v:.2f}")
    t.loc["Random", ["leaf, random network", "pneumonia, random network"]] = "–"
    with open("results/object_check.md", "w", encoding="utf8") as f:
        f.write("Table Y: share of the strongest attributions on the leaf (top 10%) and in the lungs (top 5%), "
                "trained network and network with random weights, 120 images per dataset. Means over images with a non-constant map, "
                "blank = constant on every image\n\n" + t.to_markdown() + "\n")
    print(t.to_string())


if __name__ == "__main__":
    main()
