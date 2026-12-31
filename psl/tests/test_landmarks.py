import numpy as np
from utils.landmarks import normalize


def hand(seed=0):
    return np.random.default_rng(seed).random(63)


def test_translation_invariance():
    raw = hand()
    shifted = raw + np.tile([0.3, 0.2, 0.0], 21)
    assert np.allclose(normalize(raw), normalize(shifted))


def test_scale_invariance():
    raw = hand()
    assert np.allclose(normalize(raw), normalize(raw * 2))


def test_zero_scale_returns_none():
    assert normalize(np.full(63, 0.5)) is None


def test_output_length():
    assert normalize(hand()).shape == (63,)
    assert normalize(np.concatenate([hand(1), hand(2)])).shape == (126,)


def test_two_hands_order_independent():
    a, b = hand(1), hand(2)
    assert np.allclose(normalize(np.concatenate([a, b])), normalize(np.concatenate([b, a])))


def test_known_output():
    pts = np.zeros((21, 3)); pts[9] = [0.0, 2.0, 0.0]; pts[4] = [1.0, 2.0, 0.5]
    pts += [5, 5, 0]
    out = normalize(pts.ravel()).reshape(21, 3)
    assert np.allclose(out[0], 0) and np.allclose(out[9], [0, 1, 0]) and np.allclose(out[4], [0.5, 1, 0.25])
