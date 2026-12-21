import argparse
import json
import platform
from pathlib import Path

import pandas as pd
import tensorflow as tf

from model.runtime import setup
from xai.config import DOMAINS, EVALUATION, EXPLAINER, METHODS, METRICS
from xai.domains import background_sample, evaluation_sample, load_domain
from xai.evaluator import Evaluator, summarize
from xai.explainers import build_explainers


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate post-hoc XAI methods on one domain")
    p.add_argument("--domain", required=True, choices=list(DOMAINS))
    p.add_argument("--data_root", default="data")
    p.add_argument("--splits", default="splits")
    p.add_argument("--models", default="models")
    p.add_argument("--out", default="results")
    p.add_argument("--per_class", type=int, default=None, help="Images per class (default from config)")
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N sampled images")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--metrics", nargs="*", default=METRICS, choices=METRICS)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    setup(args.seed)
    domain = load_domain(args.domain, args.data_root, args.splits, args.models)
    out_dir = Path(args.out) / args.domain
    out_dir.mkdir(parents=True, exist_ok=True)

    per_class = args.per_class or domain.cfg["per_class"]
    files, labels, accuracy = evaluation_sample(domain, per_class, args.seed)
    if args.limit:
        files, labels = files[:args.limit], labels[:args.limit]
    background = background_sample(domain, EXPLAINER["shap_background"], args.seed)
    pd.DataFrame({"image_id": [Path(f).stem for f in files], "file": files, "label": labels}).to_csv(
        out_dir / "sample.csv", index=False)
    run_info = {"domain": args.domain, "test_accuracy": accuracy, "n_images": len(files), "per_class": per_class,
                "seed": args.seed, "value_range": domain.value_range, "clip": domain.clip, "domain_config": domain.cfg,
                "explainer_config": EXPLAINER, "evaluation_config": EVALUATION, "methods": args.methods,
                "tensorflow": tf.__version__, "python": platform.python_version(),
                "gpus": [d.name for d in tf.config.list_logical_devices("GPU")]}
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=1, default=str))
    print(f"{args.domain}: test accuracy {accuracy:.4f}, {len(files)} images, value range {domain.value_range}")

    explainers = build_explainers(domain.model, domain.cfg, background, domain.to_rgb, args.methods)
    evaluator = Evaluator(domain.model, explainers, domain.value_range, domain.clip,
                          domain.cfg["selectivity_patch"], args.seed)
    images = domain.load(files)
    per_image = evaluator.run(images, labels, [Path(f).stem for f in files], out_dir, args.metrics, args.domain)
    summary = summarize(per_image)
    summary.to_csv(out_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
