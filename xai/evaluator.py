import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from skimage.metrics import structural_similarity
from skimage.transform import resize

from .config import EVALUATION, METRICS
from .explainers import predict, target_score


def to_2d(attribution, signed=None):
    a = np.asarray(attribution, dtype=np.float64)
    a = a if (EVALUATION["signed_maps"] if signed is None else signed) else np.abs(a)
    return a.sum(axis=-1) if a.ndim == 3 else a


def normalize(m):
    lo, hi = m.min(), m.max()
    return (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)


def ranking(scores, rng):
    flat = scores.ravel()
    return np.lexsort((rng.random(flat.size), -flat))


class Evaluator:
    def __init__(self, model, explainers, value_range, clip, selectivity_patch, seed=42):
        self.model = model
        self.explainers = explainers
        self.binary = model.output_shape[-1] == 1
        self.lo, self.hi = value_range
        self.clip = clip
        self.patch = selectivity_patch
        self.seed = seed

    def score(self, batch, target):
        return target_score(predict(self.model, batch.astype(np.float32)), target, self.binary)

    def faithfulness(self, x, m, target, rng, baseline=None, steps=None):
        _, H, W, C = x.shape
        order = ranking(m, rng)
        fractions = np.linspace(0, 1, steps or EVALUATION["insertion_steps"])
        base = np.zeros((H * W, C), dtype=np.float32) if baseline is None else baseline.reshape(H * W, C).astype(np.float32)
        batch = np.repeat(base[None], len(fractions), axis=0)
        flat = x.reshape(H * W, C)
        for k, f in enumerate(fractions):
            top = order[:int(f * H * W)]
            batch[k, top] = flat[top]
        p0 = self.score(x, target)[0]
        residual = p0 - self.score(batch.reshape(-1, H, W, C), target)
        return float(np.trapezoid(residual, fractions))

    def _deletion_curve(self, x, order, gw, target, baseline):
        P = self.patch
        batch = np.repeat(x, len(order) + 1, axis=0)
        for k, idx in enumerate(order, start=1):
            i, j = divmod(int(idx), gw)
            batch[k:, i * P:(i + 1) * P, j * P:(j + 1) * P, :] = baseline[:, i * P:(i + 1) * P, j * P:(j + 1) * P, :]
        return self.score(batch, target)

    def selectivity(self, x, m, target, rng, baselines=None):
        _, H, W, _ = x.shape
        P = self.patch
        gh, gw = -(-H // P), -(-W // P)
        padded = np.zeros((gh * P, gw * P))
        padded[:H, :W] = m
        valid = np.zeros_like(padded)
        valid[:H, :W] = 1
        order = ranking(padded.reshape(gh, P, gw, P).sum(axis=(1, 3)) / valid.reshape(gh, P, gw, P).sum(axis=(1, 3)), rng)
        scores = []
        for b in [np.zeros_like(x)] if baselines is None else baselines:
            morf = self._deletion_curve(x, order, gw, target, b[None] if b.ndim == 3 else b)
            lerf = self._deletion_curve(x, order[::-1], gw, target, b[None] if b.ndim == 3 else b)
            scores.append(np.mean(lerf[1:] - morf[1:]) / max(morf[0], 1e-9))
        return float(np.mean(scores))

    def _perturbed_maps(self, x, target, fn, n, sigma, seed):
        rng = np.random.default_rng(seed)
        for i in range(n):
            xp = x + rng.normal(0.0, sigma * (self.hi - self.lo), x.shape)
            if self.clip:
                xp = np.clip(xp, self.lo, self.hi)
            yield normalize(to_2d(fn(xp.astype(np.float32), target, seed + i + 1)))

    def robustness(self, x, m, target, fn, seed, pooled=False):
        ref = normalize(m)
        maps = list(self._perturbed_maps(x, target, fn, EVALUATION["robustness_n"], EVALUATION["robustness_sigma"], seed))
        full = float(np.mean([structural_similarity(ref, mp, data_range=1.0, win_size=7) for mp in maps]))
        if not pooled:
            return full
        g = (EVALUATION["pooled_grid"],) * 2
        ref_p = normalize(resize(ref, g, anti_aliasing=True))
        return full, float(np.mean([structural_similarity(ref_p, normalize(resize(mp, g, anti_aliasing=True)), data_range=1.0, win_size=7)
                                    for mp in maps]))

    def sensitivity(self, x, m, target, fn, seed):
        ref = normalize(m)
        return float(np.mean([np.abs(ref - mp).mean()
                              for mp in self._perturbed_maps(x, target, fn, EVALUATION["sensitivity_n"],
                                                             EVALUATION["sensitivity_sigma"], seed + 500)]))

    def explain(self, fn, x, target, seed):
        gpu = bool(tf.config.list_logical_devices("GPU"))
        if gpu:
            tf.config.experimental.reset_memory_stats("GPU:0")
        start = time.perf_counter()
        attribution = np.asarray(fn(x, target, seed), dtype=np.float64)
        runtime = time.perf_counter() - start
        peak = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20 if gpu else np.nan
        return attribution, runtime, peak

    def run(self, images, labels, ids, out_dir, metrics=METRICS, domain=""):
        out_dir = Path(out_dir)
        (out_dir / "maps").mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "per_image.csv"
        done = set()
        if csv_path.exists():
            prev = pd.read_csv(csv_path, dtype={"image_id": str})
            done = set(zip(prev.image_id, prev.method))
        fields = ["domain", "image_id", "label", "target", "p_target", "baseline_score", "method", "runtime_s",
                  "gpu_peak_mb", "constant_map"] + list(metrics) + (["robustness_pooled"] if "robustness" in metrics else [])
        new_file = not csv_path.exists()
        warmed = set()
        with open(csv_path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            if new_file:
                writer.writeheader()
            for i, (x, label, image_id) in enumerate(zip(images, labels, ids)):
                x = x[None].astype(np.float32)
                target = int(label)
                p_target = float(self.score(x, target)[0])
                baseline_score = float(self.score(np.zeros_like(x), target)[0])
                map_file = out_dir / "maps" / f"{image_id}.npz"
                maps = dict(np.load(map_file)) if map_file.exists() else {}
                for j, (name, fn) in enumerate(self.explainers.items()):
                    if (str(image_id), name) in done:
                        continue
                    seed = self.seed + 1000 * i + j
                    if name not in warmed:
                        fn(x, target, seed)
                        warmed.add(name)
                    attribution, runtime, peak = self.explain(fn, x, target, seed)
                    m = to_2d(attribution)
                    maps[name] = np.asarray(attribution, dtype=np.float32).reshape(x.shape[1:3] + (-1,)).sum(-1)
                    rng = np.random.default_rng(seed)
                    row = {"domain": domain, "image_id": image_id, "label": int(label), "target": target,
                           "p_target": p_target, "baseline_score": baseline_score, "method": name, "runtime_s": runtime, "gpu_peak_mb": peak,
                           "constant_map": bool(m.max() == m.min())}
                    for metric in metrics:
                        if metric in ("faithfulness", "selectivity"):
                            row[metric] = getattr(self, metric)(x, m, target, rng)
                        elif metric == "robustness":
                            row["robustness"], row["robustness_pooled"] = self.robustness(x, m, target, fn, seed, True)
                        else:
                            row[metric] = getattr(self, metric)(x, m, target, fn, seed)
                    writer.writerow(row)
                    fh.flush()
                    np.savez_compressed(map_file, **maps)
                    print(f"[{i + 1}/{len(images)}] {name}: " + ", ".join(
                        f"{k}={row[k]:.4f}" for k in metrics) + f", {runtime:.2f}s", flush=True)
        return pd.read_csv(csv_path, dtype={"image_id": str})


def informative(per_image):
    return per_image.baseline_score < EVALUATION["informative_baseline_ratio"] * per_image.p_target


def summarize(per_image, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for method, g in per_image.groupby("method", sort=False):
        valid = ~g.constant_map.astype(bool)
        mask = informative(g) & valid
        sel = (informative(g) | (g.get("selectivity_baseline", "zero") == "normal_reference")) & valid
        row = {"method": method, "n": len(g), "n_constant": int((~valid).sum()), "n_informative": int(mask.sum()),
               "n_selectivity": int(sel.sum()),
               "runtime_s_median": g.runtime_s.median()}
        g = g.assign(faithfulness_norm=g.faithfulness / (g.p_target - g.baseline_score)) if "faithfulness" in g else g
        for metric in [c for c in METRICS + ["faithfulness_norm", "robustness_pooled"] if c in g]:
            v = (g[metric][sel] if metric == "selectivity" else g[metric][mask] if metric in ("faithfulness", "faithfulness_norm")
                 else g[metric][valid]).to_numpy()
            if len(v) == 0:
                continue
            boot = rng.choice(v, (n_boot, len(v))).mean(axis=1)
            row.update({f"{metric}_mean": v.mean(), f"{metric}_std": v.std(ddof=1),
                        f"{metric}_ci_low": np.percentile(boot, 2.5), f"{metric}_ci_high": np.percentile(boot, 97.5)})
        rows.append(row)
    return pd.DataFrame(rows)
