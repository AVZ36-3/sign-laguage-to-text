"""One command to clean the recordings and train the model.

    python train_model.py                  (uses everything in data/raw, version v1)
    python train_model.py --version v2     (after recording more data)

Steps: data/raw/*.csv -> clean dataset (data/processed) -> compare 3 models -> save model/psl_classifier.pkl
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from collector.data_pipeline import DatasetPipeline  # noqa: E402
from model import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    v = ap.parse_args().version
    df = DatasetPipeline().run(v)
    print(f"\nClean dataset: {len(df)} rows, {df['person_id'].nunique()} people, {df['sign_label'].nunique()} signs")
    counts = df["sign_label"].value_counts()
    print("Rows per sign:", dict(counts))
    missing = [s for s in config.SIGN_LIST if s not in set(df["sign_label"])]
    if missing:
        print("WARNING - no recordings for:", ", ".join(missing))
    if "none" not in set(df["sign_label"]):
        print("WARNING - record the 'none' class (resting hand) or the app will invent words.")
    print("\nTraining (this can take a minute)...\n")
    train.main(str(config.PROCESSED_DIR / f"psl_dataset_clean_{v}.csv"), v)
    print("\nDone. Start the app with:  python manage.py runserver")


if __name__ == "__main__":
    main()
