import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
from skimage.transform import resize

from analysis import LOWER, blocks
from xai.config import EVALUATION, EXPLAINER, METHODS

SUBSET = {"leaf": 2, "eurosat": 3, "pneumonia": 15}
NOISE_IMAGES = 15
SIGMAS = (0.025, 0.05, 0.1, 0.2)
NOISE_N = 3
SEED_OFFSETS = (1, 2)
FIELDS = ["domain", "study", "variant", "method", "image_id", "label", "p_target", "baseline_score",
          "selectivity_baseline", "constant_map", "faithfulness", "selectivity", "robustness", "robustness_pooled", "sensitivity"]


def explainer_variants(cfg):
    patch, stride = cfg["occlusion"]
    slic, lrp = cfg["slic"], EXPLAINER["lrp"]
    rule = lambda name, key, v: {"lrp": {**lrp, name: {**lrp[name], key: v}}}
    return [("SmoothGrad", "samples 50", {"smoothgrad_samples": 50}, {}, None),
            ("SmoothGrad", "samples 200", {"smoothgrad_samples": 200}, {}, None),
            ("SmoothGrad", "noise 0.1", {"smoothgrad_noise": 0.1}, {}, None),
            ("SmoothGrad", "noise 0.4", {"smoothgrad_noise": 0.4}, {}, None),
            ("IntegratedGradients", "steps 100", {"ig_steps": 100}, {}, None),
            ("IntegratedGradients", "steps 400", {"ig_steps": 400}, {}, None),
            ("SHAP", "background 50", {}, {}, 50),
            ("SHAP", "background 200", {}, {}, 200),
            ("LIME", "samples 500", {"lime_samples": 500}, {}, None),
            ("LIME", "samples 2000", {"lime_samples": 2000}, {}, None),
            ("LIME", f"segments {slic['n_segments'] // 2}", {}, {"slic": {**slic, "n_segments": slic["n_segments"] // 2}}, None),
            ("LIME", f"segments {slic['n_segments'] * 2}", {}, {"slic": {**slic, "n_segments": slic["n_segments"] * 2}}, None),
            ("Occlusion", f"patch {patch // 2}", {}, {"occlusion": (patch // 2, max(stride // 2, 1))}, None),
            ("Occlusion", f"patch {patch * 2}", {}, {"occlusion": (patch * 2, stride * 2)}, None),
            ("LRP-Epsilon", "epsilon 0.125", rule("Epsilon", "epsilon", 0.125), {}, None),
            ("LRP-Epsilon", "epsilon 0.5", rule("Epsilon", "epsilon", 0.5), {}, None),
            ("LRP-Gamma", "gamma 0.125", rule("Gamma", "gamma", 0.125), {}, None),
            ("LRP-Gamma", "gamma 0.5", rule("Gamma", "gamma", 0.5), {}, None)]


def pick_subset(sample, per_class):
    rng = np.random.default_rng(0)
    groups = [g.iloc[rng.permutation(len(g))[:per_class]] for _, g in sample.groupby("label")]
    return pd.concat([pd.concat([g.iloc[[k]] for g in groups if k < len(g)]) for k in range(per_class)])


def removal(ev, x, m, target, seed, refs=None, baseline=None, steps=None, faith=True, select=True):
    rng = np.random.default_rng(seed)
    out = {}
    if faith:
        out["faithfulness"] = ev.faithfulness(x, m, target, rng, baseline, steps)
    else:
        rng.random(m.size)
    if select and refs is not None:
        def ref_rng():
            r = np.random.default_rng(seed)
            r.random(m.size)
            return r
        out["selectivity"] = float(np.mean([ev.selectivity(x, m, target, ref_rng(), [ref]) for ref in refs]))
    elif select:
        out["selectivity"] = ev.selectivity(x, m, target, rng, None if baseline is None else [baseline])
    return out


def noise_metrics(ev, x, m, target, fn, seed):
    from xai.evaluator import normalize
    ref = normalize(m)
    g = (EVALUATION["pooled_grid"],) * 2
    ref_p = normalize(resize(ref, g, anti_aliasing=True))
    out = []
    for k, sigma in enumerate(SIGMAS):
        maps = list(ev._perturbed_maps(x, target, fn, NOISE_N, sigma, seed + 3000 + 100 * k))
        out.append((f"sigma {sigma}", {
            "robustness": float(np.mean([structural_similarity(ref, mp, data_range=1.0, win_size=7) for mp in maps])),
            "robustness_pooled": float(np.mean([structural_similarity(ref_p, normalize(resize(mp, g, anti_aliasing=True)),
                                                                      data_range=1.0, win_size=7) for mp in maps])),
            "sensitivity": float(np.mean([np.abs(ref - mp).mean() for mp in maps]))}))
    return out


def run(args):
    from model.runtime import setup
    from xai.domains import background_sample, load_domain
    from xai.evaluator import Evaluator, to_2d
    from xai.explainers import build_explainers

    res = Path(args.results) / args.domain
    info = json.loads((res / "run_info.json").read_text())
    seed0 = info["seed"]
    setup(seed0)
    domain = load_domain(args.domain, args.data_root, "splits", "models")
    background = background_sample(domain, EXPLAINER["shap_background"], seed0)
    assert np.allclose(domain.value_range, info["value_range"]), (domain.value_range, info["value_range"])
    sample = pd.read_csv(res / "sample.csv", dtype={"image_id": str})
    subset = pick_subset(sample, SUBSET[args.domain])
    if args.limit:
        subset = subset.iloc[:args.limit]
    refs = None
    if args.domain == "pneumonia":
        ref_ids = json.loads((res / "selectivity_reference_refs.json").read_text())
        refs = domain.load(sample.set_index("image_id").loc[ref_ids, "file"].tolist()).astype(np.float32)

    cfg, patch = domain.cfg, domain.cfg["selectivity_patch"]
    ev = Evaluator(domain.model, {}, domain.value_range, domain.clip, patch, seed0)
    ev_patch = {p: Evaluator(domain.model, {}, domain.value_range, domain.clip, p, seed0) for p in (patch // 2, patch * 2)}
    default = build_explainers(domain.model, cfg, background, domain.to_rgb)
    variants = [(method, label, build_explainers(domain.model, {**cfg, **c}, background_sample(domain, bg, seed0) if bg else background,
                                                 domain.to_rgb, [method], {**EXPLAINER, **p})[method])
                for method, label, p, c, bg in explainer_variants(cfg)]
    mean_image = background.mean(axis=0, keepdims=True)
    blur_sigma = domain.model.input_shape[1] / 16

    out_dir = Path(args.out) / args.domain
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sensitivity.csv"
    done = set(pd.read_csv(path, dtype={"image_id": str}).image_id) if path.exists() else set()
    images = domain.load(subset.file.tolist())
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for pos, ((i, s), img) in enumerate(zip(subset.iterrows(), images)):
            if s.image_id in done:
                continue
            x = img[None].astype(np.float32)
            target = int(s.label)
            p_target = float(ev.score(x, target)[0])
            zero_score = float(ev.score(np.zeros_like(x), target)[0])
            use_refs = refs is not None and not zero_score < EVALUATION["informative_baseline_ratio"] * p_target
            img_refs = refs if use_refs else None
            sel_base = "normal_reference" if use_refs else "zero"
            blur = gaussian_filter(x, (0, blur_sigma, blur_sigma, 0))
            alt = {"baseline blur": blur, "baseline mean": mean_image}
            alt_score = {k: float(ev.score(b, target)[0]) for k, b in alt.items()}
            rows = []

            def add(study, variant, method, m, metrics, baseline_score=zero_score, sel=sel_base):
                rows.append({"domain": args.domain, "study": study, "variant": variant, "method": method, "image_id": s.image_id,
                             "label": target, "p_target": p_target, "baseline_score": baseline_score, "selectivity_baseline": sel,
                             "constant_map": bool(m.max() == m.min()), **metrics})

            seed_of = {name: seed0 + 1000 * i + j for j, name in enumerate(METHODS)}
            maps = {}
            for name, fn in default.items():
                maps[name] = m = to_2d(fn(x, target, seed_of[name]))
                add("default", "default", name, m, removal(ev, x, m, target, seed_of[name], img_refs))
            for method, label, fn in variants:
                m = to_2d(fn(x, target, seed_of[method]))
                add("explainer", label, method, m, removal(ev, x, m, target, seed_of[method], img_refs))
            for name, m in maps.items():
                sd = seed_of[name]
                for label, b in alt.items():
                    add("evaluation", label, name, m, removal(ev, x, m, target, sd, baseline=b), alt_score[label], "variant")
                add("evaluation", f"insertion steps {2 * EVALUATION['insertion_steps']}", name, m,
                    removal(ev, x, m, target, sd, steps=2 * EVALUATION["insertion_steps"], select=False))
                for p, e in ev_patch.items():
                    add("evaluation", f"patch {p}", name, m, removal(e, x, m, target, sd, img_refs, faith=False))
            for k in SEED_OFFSETS:
                for name, fn in default.items():
                    sd = seed0 + 100_000 * k + 1000 * i + METHODS.index(name)
                    m = to_2d(fn(x, target, sd))
                    add("seed", f"seed +{k}", name, m, removal(ev, x, m, target, sd, img_refs))
            if pos < NOISE_IMAGES:
                for name, fn in default.items():
                    for label, metrics in noise_metrics(ev, x, maps[name], target, fn, seed_of[name]):
                        add("noise", label, name, maps[name], metrics)
            writer.writerows(rows)
            fh.flush()
            print(f"[{pos + 1}/{len(subset)}] {s.image_id}: {len(rows)} rows", flush=True)


def ordering(rows, metric, methods=None):
    w = blocks(rows, metric)
    w = w[[c for c in w.columns if c != "Random" and (methods is None or c in methods)]]
    return (w if metric in LOWER else -w).rank(axis=1).mean(), w


def compare(ref, var, metric, changed=None):
    r_ref, w_ref = ordering(ref, metric)
    r_var, w_var = ordering(var, metric)
    common = r_ref.index.intersection(r_var.index)
    images = w_ref.index.intersection(w_var.index)
    r_ref, _ = ordering(ref[ref.image_id.isin(images)], metric, common)
    r_var, _ = ordering(var[var.image_id.isin(images)], metric, common)
    row = {"metric": metric, "n_images": len(images), "n_methods": len(common),
           "spearman": spearmanr(r_ref[common], r_var[common]).statistic,
           "top2_ref": ", ".join(r_ref.sort_values().index[:2]), "top2_var": ", ".join(r_var.sort_values().index[:2])}
    if changed in common:
        pos = lambda r: int(r.rank()[changed])
        row.update({"rank_ref": pos(r_ref), "rank_var": pos(r_var),
                    "mean_ref": w_ref.loc[images, changed].mean(), "mean_var": w_var.loc[images, changed].mean()})
    return row


def report(args):
    out = []
    for domain in args.domains:
        path = Path(args.results) / domain / "sensitivity.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path, dtype={"image_id": str})
        stored = pd.read_csv(Path(args.results) / domain / "per_image.csv", dtype={"image_id": str})
        ref_sel = Path(args.results) / domain / "selectivity_reference.csv"
        if ref_sel.exists():
            r = pd.read_csv(ref_sel, dtype={"image_id": str}).set_index(["image_id", "method"]).selectivity
            key = stored.set_index(["image_id", "method"]).index
            stored.loc[key.isin(r.index), "selectivity"] = r.loc[key[key.isin(r.index)]].to_numpy()
        check = d[d.study == "default"].merge(stored, on=["image_id", "method"], suffixes=("", "_stored"))
        for metric in ("faithfulness", "selectivity"):
            diff = (check[metric] - check[f"{metric}_stored"]).abs()
            print(f"{domain} reproduction {metric}: {len(check)} pairs, max |diff| {diff.max():.2e}, median {diff.median():.2e}")
        base = d[d.study == "default"]
        for (study, variant), g in d[d.study.isin(["explainer", "evaluation", "seed"])].groupby(["study", "variant"], sort=False):
            changed = g.method.iloc[0] if study == "explainer" else None
            var = pd.concat([base[base.method != changed], g]) if changed else g
            for metric in ("faithfulness", "selectivity"):
                if g[metric].notna().any():
                    out.append({"domain": domain, "study": study, "variant": variant, "method": changed,
                                **compare(base, var, metric, changed)})
        noise = d[d.study == "noise"]
        for metric, ref_level in (("robustness", "sigma 0.1"), ("robustness_pooled", "sigma 0.1"), ("sensitivity", "sigma 0.05")):
            for variant, g in noise.groupby("variant"):
                if variant != ref_level:
                    out.append({"domain": domain, "study": "noise", "variant": variant,
                                **compare(noise[noise.variant == ref_level], g, metric)})
        seeds = d[d.study.isin(["default", "seed"])]
        for metric in ("faithfulness", "selectivity"):
            means = pd.DataFrame({v: blocks(g, metric).mean() for v, g in seeds.groupby("variant")})
            spread = (means.max(axis=1) - means.min(axis=1)).drop("Random", errors="ignore")
            print(f"{domain} seed spread of method means ({metric}): max {spread.max():.4f} ({spread.idxmax()})")
    table = pd.DataFrame(out)
    table.to_csv(Path(args.results) / "sensitivity_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description="One-factor sensitivity of the method ranking to explainer and evaluation settings")
    p.add_argument("--domain")
    p.add_argument("--domains", nargs="+", default=["leaf", "eurosat", "pneumonia"])
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results")
    p.add_argument("--data_root", default="data")
    p.add_argument("--limit", type=int)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    report(args) if args.report else run(args)


if __name__ == "__main__":
    main()
