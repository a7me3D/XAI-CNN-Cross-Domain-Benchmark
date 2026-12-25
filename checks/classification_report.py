import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from model.runtime import setup
from xai.domains import load_domain, predicted_labels


def main():
    p = argparse.ArgumentParser(description="Test-set classification report and confusion matrix per domain (Tables 9-11)")
    p.add_argument("--domains", nargs="+", default=["leaf", "eurosat", "pneumonia"])
    p.add_argument("--results", default="results")
    args = p.parse_args()
    setup(42)
    for d in args.domains:
        domain = load_domain(d, "data", "splits", "models")
        files, y = domain.test
        pred = np.concatenate([predicted_labels(domain.model, domain.load(files[i:i + 256])) for i in range(0, len(files), 256)])
        out = Path(args.results) / d
        report = classification_report(y, pred, labels=range(len(domain.classes)), target_names=domain.classes, digits=4, output_dict=True)
        pd.DataFrame(report).T.to_csv(out / "classification_report.csv")
        pd.DataFrame(confusion_matrix(y, pred, labels=range(len(domain.classes))), index=domain.classes, columns=domain.classes).to_csv(out / "confusion_matrix.csv")
        print(d, "n", len(y), "accuracy", round(report["accuracy"], 4), "macro F1", round(report["macro avg"]["f1-score"], 4))


if __name__ == "__main__":
    main()
