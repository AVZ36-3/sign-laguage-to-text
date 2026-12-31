"""Compare RF / KNN / MLP with leave-one-person-out, retrain the winner, save the package.
Usage: python model/train.py data/processed/psl_dataset_clean_v1.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from model.model_trainer import PSLClassifier, loso_evaluate  # noqa: E402


def main(csv_path, version="v1"):
    df = pd.read_csv(csv_path)
    fcols = [c for c in df.columns if c.startswith("f")]
    X, y, groups = df[fcols].values, df["sign_label"].values, df["person_id"].values
    if len(set(groups)) < 2:
        raise SystemExit("Need data from at least 2 different people (person ids) to test on an unseen "
                         "person. Record with --person P01 and --person P02, then run the pipeline again.")
    rows = []
    for mt in ["random_forest", "knn", "mlp"]:
        t0 = time.perf_counter()
        r = loso_evaluate(X, y, groups, mt)
        rows.append({"model": mt, "acc_mean": r["acc_mean"], "acc_std": r["acc_std"],
                     "f1_mean": r["f1_mean"], "f1_std": r["f1_std"],
                     "train_time_s": time.perf_counter() - t0})
        print(rows[-1])
    table = pd.DataFrame(rows)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORT_DIR / "model_comparison.csv", index=False)
    best = table.sort_values("f1_mean", ascending=False).iloc[0]["model"]
    clf = PSLClassifier(best, n_features=X.shape[1]).train(X, y, version)
    t = []
    for x in X[:200]:
        s = time.perf_counter(); clf.predict(x); t.append((time.perf_counter() - s) * 1000)
    clf.meta.update({"loso_f1": float(table.f1_mean.max()), "infer_ms_mean": float(np.mean(t))})
    clf.save(config.MODEL_PATH)
    print(f"Saved {best} -> {config.MODEL_PATH} (mean inference {np.mean(t):.2f} ms)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "v1")
