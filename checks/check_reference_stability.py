import itertools
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, wilcoxon

path = sys.argv[1] if len(sys.argv) > 1 else "results/pneumonia/selectivity_reference.csv"
d = pd.read_csv(path)
d = d[~d.constant_map]
refs = [c for c in d if c.startswith("selectivity_ref")]
means = d.groupby("method")[refs + ["selectivity"]].mean()
methods = [m for m in means.index if m not in ("Random", "RandomCAM")]
print(means.sort_values("selectivity", ascending=False).round(3).to_string())
pairs = list(itertools.combinations(refs, 2))
rho = [spearmanr(means.loc[methods, a], means.loc[methods, b])[0] for a, b in pairs]
tau = [kendalltau(means.loc[methods, a], means.loc[methods, b])[0] for a, b in pairs]
print(f"\nbetween references, explanation methods: Spearman min {min(rho):.3f} mean {np.mean(rho):.3f}, Kendall min {min(tau):.3f} mean {np.mean(tau):.3f}")
loo = [spearmanr(means.loc[methods, "selectivity"], d.groupby("method")[[r for r in refs if r != x]].mean().mean(1).loc[methods])[0] for x in refs]
print("leave one reference out against the mean:", np.round(loo, 3).tolist())
pvals = {}
for r in refs + ["selectivity"]:
    w = d.pivot(index="image_id", columns="method", values=r)
    pvals[r] = {m: wilcoxon(w[m], w["Random"]).pvalue for m in w if m != "Random"}
    print(f"{r}: Random {w.Random.mean():.3f} (vs 0 p={wilcoxon(w.Random).pvalue:.2f}), RandomCAM {w.RandomCAM.mean():.3f}")
print("\nWilcoxon against Random, p:\n" + pd.DataFrame(pvals).map(lambda v: f"{v:.1e}").to_string())
sign = np.sign(d[refs].values)
print("\nshare of images with the same sign under every reference:")
print(d.assign(same=np.abs(sign.sum(1)) == len(refs)).groupby("method").same.mean().round(2).sort_values().to_string())
