"""DatasetPipeline: raw CSVs -> one clean, validated dataset + report.
Usage: python collector/data_pipeline.py --version v1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from utils.landmarks import normalize  # noqa: E402

META = ["sign_label", "person_id", "session_id", "condition"]


class DatasetPipeline:
    def __init__(self, raw_dir=config.RAW_DIR, out_dir=config.PROCESSED_DIR):
        self.raw_dir, self.out_dir, self.dropped = Path(raw_dir), Path(out_dir), {}

    def run(self, version="v1"):
        files = sorted(self.raw_dir.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"no CSVs in {self.raw_dir}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        fcols = [c for c in df.columns if c not in META]
        n = len(df)

        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=fcols + ["sign_label"])
        self.dropped["nan_or_inf"] = n - len(df); n = len(df)
        df = df.drop_duplicates(); self.dropped["duplicates"] = n - len(df)

        norm = [normalize(r) for r in df[fcols].values]
        ok = np.array([v is not None for v in norm])
        self.dropped["zero_scale"] = int((~ok).sum())
        df, norm = df[ok].copy(), np.vstack([v for v in norm if v is not None])
        df[fcols] = norm

        keep = (np.abs(norm) <= 10).all(axis=1)
        self.dropped["outliers"] = int((~keep).sum()); df = df[keep]

        cap = int(1.25 * df.sign_label.value_counts().median())
        df = pd.concat([g.sample(cap, random_state=0) if len(g) > cap else g
                        for _, g in df.groupby("sign_label")], ignore_index=True)

        self.out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.out_dir / f"psl_dataset_clean_{version}.csv", index=False)
        report = {"rows": len(df), "dropped": self.dropped,
                  "rows_per_sign_per_person": df.groupby(["sign_label", "person_id"]).size()
                  .unstack(fill_value=0).to_dict(),
                  "small_classes": [k for k, v in df.sign_label.value_counts().items() if v < 100]}
        (self.out_dir / "dataset_report.json").write_text(json.dumps(report, indent=2, default=int))
        return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--version", default="v1")
    DatasetPipeline().run(ap.parse_args().version)
