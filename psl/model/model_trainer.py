"""PSLClassifier: train / evaluate / predict / save / load, plus leave-one-person-out helper."""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.augment import augment_batch  # noqa: E402
from utils.features_extra import ExtraFeatures  # noqa: E402

ESTIMATORS = {
    "random_forest": lambda p: RandomForestClassifier(**{"n_estimators": 200, "random_state": 0, "n_jobs": -1, **p}),
    "knn": lambda p: KNeighborsClassifier(**{"n_neighbors": 5, "weights": "distance", **p}),
    "mlp": lambda p: MLPClassifier(**{"hidden_layer_sizes": (128, 64), "max_iter": 500,
                                      "early_stopping": True, "random_state": 0, **p}),
}


class PSLClassifier:
    """Example: clf = PSLClassifier("knn"); clf.train(X, y); label, conf = clf.predict(x)"""

    def __init__(self, model_type="random_forest", params=None, use_extra=False,
                 n_features=63, feature_spec="v1.0"):
        if model_type not in ESTIMATORS:
            raise ValueError(f"model_type must be one of {list(ESTIMATORS)}")
        self.model_type, self.params = model_type, dict(params or {})
        self.use_extra, self.n_features, self.feature_spec = use_extra, n_features, feature_spec
        self.encoder, self.meta = LabelEncoder(), {}
        steps = [("extra", ExtraFeatures())] if use_extra else []
        steps += [("scaler", StandardScaler()), ("clf", ESTIMATORS[model_type](self.params))]
        self.pipeline = Pipeline(steps)

    def train(self, X, y, dataset_version="v1"):
        X = np.asarray(X, dtype=float)
        self.pipeline.fit(X, self.encoder.fit_transform(y))
        est = self.pipeline.named_steps["clf"]
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1                      # single-sample inference is faster single-thread
        self.meta = {"model_type": self.model_type, "params": self.params,
                     "use_extra": self.use_extra, "feature_spec": self.feature_spec,
                     "sklearn_version": sklearn.__version__, "date": str(date.today()),
                     "dataset_version": dataset_version, "classes": list(self.encoder.classes_)}
        return self

    def predict(self, x):
        """One vector -> (label: str, confidence: float)."""
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {x.size}")
        proba = self.pipeline.predict_proba(x.reshape(1, -1))[0]
        i = int(np.argmax(proba))
        return str(self.encoder.classes_[i]), float(proba[i])

    def predict_batch(self, X):
        idx = self.pipeline.predict(np.asarray(X, dtype=float))
        return self.encoder.inverse_transform(idx)

    def evaluate(self, X, y):
        pred = self.predict_batch(X)
        return {"accuracy": accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro"),
                "report": classification_report(y, pred, output_dict=True, zero_division=0),
                "confusion": confusion_matrix(y, pred, labels=self.encoder.classes_)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"obj": self}, path)
        joblib.dump(self.encoder, path.parent / "label_encoder.pkl")
        (path.parent / "model_meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, path):
        """Load a saved model. Gives a clear message if scikit-learn differs from the PC that trained it."""
        path = Path(path)
        trained_with = None
        meta_file = path.parent / "model_meta.json"
        if meta_file.exists():
            trained_with = json.loads(meta_file.read_text()).get("sklearn_version")
        try:
            obj = joblib.load(path)["obj"]
        except Exception as e:
            hint = (f"The model was trained with scikit-learn {trained_with} but this PC has {sklearn.__version__}. "
                    f"Fix: pip install -r requirements.txt  (or pip install scikit-learn=={trained_with}). "
                    if trained_with and trained_with != sklearn.__version__ else "")
            raise RuntimeError(hint + f"Original error: {type(e).__name__}: {e}") from e
        if trained_with and trained_with != sklearn.__version__:
            import warnings
            warnings.warn(f"Model trained with scikit-learn {trained_with}, this PC has {sklearn.__version__}.")
        return obj


def loso_evaluate(X, y, groups, model_type="random_forest", params=None,
                  use_extra=False, augment_copies=0):
    """Leave-one-person-out. Augmentation happens inside each training fold only."""
    X, y, groups = np.asarray(X, float), np.asarray(y), np.asarray(groups)
    per_person = {}
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        Xtr, ytr = X[tr], y[tr]
        if augment_copies:
            Xtr, ytr = augment_batch(Xtr, ytr, n_copies=augment_copies)
        clf = PSLClassifier(model_type, params, use_extra, X.shape[1]).train(Xtr, ytr)
        pred = clf.predict_batch(X[te])
        per_person[str(g)] = (accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro"))
    acc = np.array([v[0] for v in per_person.values()])
    f1 = np.array([v[1] for v in per_person.values()])
    return {"acc_mean": acc.mean(), "acc_std": acc.std(), "f1_mean": f1.mean(),
            "f1_std": f1.std(), "per_person": per_person}
