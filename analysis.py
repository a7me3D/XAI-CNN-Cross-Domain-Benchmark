import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from xai.config import METRICS
from xai.evaluator import informative, summarize

LOWER = {"faithfulness", "faithfulness_norm", "sensitivity"}
NAMES = {"GradCAM": "Grad-CAM", "GradCAM++": "Grad-CAM++", "ScoreCAM": "Score-CAM", "IntegratedGradients": "Integrated Gradients",
         "LRP-Epsilon": "LRP-ε", "LRP-Gamma": "LRP-γ", "LRP-AlphaBeta": "LRP-αβ", "RandomCAM": "Random (CAM grid)"}
TABLE = [("faithfulness", "Faithfulness ↓"), ("robustness", "Robustness ↑"),
         ("sensitivity", "Attribution sensitivity ↓"), ("selectivity", "Selectivity ↑")]


def cliffs_delta(a, b):
    d = np.sign(a[:, None] - b[None, :])
    return float(d.mean())


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def with_reference(per_image, path):
    if not path.exists():
        return per_image
    ref = pd.read_csv(path, dtype={"image_id": str})
    info = per_image.drop_duplicates("image_id").set_index("image_id")[["label", "target", "p_target", "baseline_score"]]
    ref = ref.join(info, on="image_id").assign(method="RandomCAM", constant_map=False)
    return pd.concat([per_image, ref], ignore_index=True)


def with_reference_selectivity(per_image, path):
    if not path.exists():
        return per_image
    ref = pd.read_csv(path, dtype={"image_id": str})[["image_id", "method", "selectivity", "constant_map"]]
    per_image = per_image.assign(selectivity_baseline="zero")
    key = per_image.set_index(["image_id", "method"]).index
    upd = ref.set_index(["image_id", "method"])
    hit = key.isin(upd.index)
    per_image.loc[hit, "selectivity"] = upd.loc[key[hit], "selectivity"].to_numpy()
    per_image.loc[hit, "selectivity_baseline"] = "normal_reference"
    info = per_image.drop_duplicates("image_id").set_index("image_id")[["label", "target", "p_target", "baseline_score"]]
    extra = ref[~ref.set_index(["image_id", "method"]).index.isin(key)].join(info, on="image_id")
    return pd.concat([per_image, extra.assign(selectivity_baseline="normal_reference")], ignore_index=True)


def table(summary):
    f = lambda v: f"{v:.3f}".replace("-", "−")
    lines = ["| Method | " + " | ".join(t for _, t in TABLE) + " |", "| --- " * 5 + "|"]
    for _, r in summary.iterrows():
        cells = ["–" if pd.isna(r.get(f"{m}_mean")) else f"{f(r[m + '_mean'])} ({f(r[m + '_ci_low'])}–{f(r[m + '_ci_high'])})" for m, _ in TABLE]
        lines.append(f"| {NAMES.get(r.method, r.method)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def blocks(per_image, metric):
    d = per_image[~per_image.constant_map.astype(bool)]
    if metric == "selectivity":
        d = d[informative(d) | (d.get("selectivity_baseline", "zero") == "normal_reference")]
    elif metric in ("faithfulness", "faithfulness_norm"):
        d = d[informative(d)]
    w = d.pivot(index="image_id", columns="method", values=metric)
    return w.loc[:, w.isna().mean() <= 0.1].dropna()


def analyse(per_image, metric):
    if metric == "faithfulness_norm":
        per_image = per_image.assign(faithfulness_norm=per_image.faithfulness / (per_image.p_target - per_image.baseline_score))
    w = blocks(per_image, metric)
    ranks = (w if metric in LOWER else -w).rank(axis=1).mean().sort_values()
    friedman = friedmanchisquare(*[w[c] for c in w]).pvalue
    pairs = []
    for a, b in combinations(w.columns, 2):
        diff = w[a] - w[b]
        p = 1.0 if not diff.abs().sum() else wilcoxon(w[a], w[b]).pvalue
        pairs.append({"metric": metric, "a": a, "b": b, "p": p, "cliffs_delta": cliffs_delta(w[a].to_numpy(), w[b].to_numpy())})
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = holm(pairs.p)
    rank_df = pd.DataFrame({"metric": metric, "method": ranks.index, "mean": w.mean()[ranks.index].to_numpy(),
                            "mean_rank": ranks.to_numpy(), "n_images": len(w), "friedman_p": friedman})
    return rank_df, pairs


def main():
    p = argparse.ArgumentParser(description="Friedman, Wilcoxon-Holm and Cliff's delta per domain and metric")
    p.add_argument("--results", default="results")
    p.add_argument("--domains", nargs="+", default=["leaf", "eurosat", "pneumonia"])
    args = p.parse_args()
    for domain in args.domains:
        out_dir = Path(args.results) / domain
        per_image = with_reference_selectivity(pd.read_csv(out_dir / "per_image.csv", dtype={"image_id": str}),
                                               out_dir / "selectivity_reference.csv")
        summary = summarize(per_image[per_image.method != "RandomCAM"])
        summary.to_csv(out_dir / "summary.csv", index=False)
        per_image = with_reference(per_image[per_image.method != "RandomCAM"], out_dir / "smooth_random.csv").pipe(
            lambda d: pd.concat([d, per_image[per_image.method == "RandomCAM"]], ignore_index=True))
        ref = per_image[per_image.method == "RandomCAM"].assign(runtime_s=np.nan, robustness=np.nan, sensitivity=np.nan)
        (out_dir / "table.md").write_text(table(pd.concat([summary, summarize(ref)], ignore_index=True)), encoding="utf-8")
        out = [analyse(per_image, m) for m in METRICS + ["faithfulness_norm", "robustness_pooled"]]
        ranks = pd.concat([r for r, _ in out]).assign(domain=domain)
        pd.concat([q for _, q in out]).to_csv(out_dir / "pairwise.csv", index=False)
        ranks.to_csv(out_dir / "ranks.csv", index=False)


if __name__ == "__main__":
    main()
