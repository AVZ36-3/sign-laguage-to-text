import numpy as np
import pytest
from model.model_trainer import PSLClassifier, loso_evaluate
from utils.augment import augment_batch
from utils.features_extra import ExtraFeatures


def toy(n=60):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 63)); y = np.array(["a", "b", "c"] * (n // 3))
    X[y == "b"] += 2; X[y == "c"] -= 2
    return X, y


@pytest.mark.parametrize("mt", ["random_forest", "knn", "mlp"])
def test_save_load_roundtrip(tmp_path, mt):
    X, y = toy()
    clf = PSLClassifier(mt, use_extra=True).train(X, y)
    clf.save(tmp_path / "m.pkl")
    clf2 = PSLClassifier.load(tmp_path / "m.pkl")
    assert clf.predict(X[0]) == clf2.predict(X[0])
    label, conf = clf2.predict(X[0])
    assert type(label) is str and type(conf) is float


def test_wrong_length_raises():
    X, y = toy(); clf = PSLClassifier("knn").train(X, y)
    with pytest.raises(ValueError):
        clf.predict(np.zeros(10))


def test_extra_features_shape():
    assert ExtraFeatures().transform(toy()[0]).shape == (60, 63 + 25)
    assert ExtraFeatures(only_extra=True).transform(toy()[0]).shape == (60, 25)


def test_augment_shape_and_wrist():
    X, y = toy(6); Xa, ya = augment_batch(X, y, n_copies=3)
    assert Xa.shape == (24, 63) and len(ya) == 24
    X0 = X.copy(); X0[:, :3] = 0
    Xa, _ = augment_batch(X0, y, 2)
    assert np.allclose(Xa[:, :3], 0)


def test_loso_runs():
    X, y = toy(); groups = np.array(["P01", "P02", "P03", "P04"] * 15)
    assert loso_evaluate(X, y, groups, "knn")["acc_mean"] > 0.8
