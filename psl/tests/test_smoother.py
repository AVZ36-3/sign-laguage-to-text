from utils.smoother import PredictionSmoother


def test_steady_label_from_7th_frame():
    sm = PredictionSmoother()
    out = [sm.update("hello", 0.9) for _ in range(10)]
    assert out[:6] == [None] * 6 and all(o == "hello" for o in out[6:])


def test_alternating_returns_none():
    sm = PredictionSmoother()
    assert all(sm.update(l, 0.9) is None for l in ["a", "b"] * 10)


def test_low_confidence_none():
    sm = PredictionSmoother()
    assert all(sm.update("hello", 0.5) is None for _ in range(10))


def test_none_frames_never_return_word():
    sm = PredictionSmoother()
    assert all(sm.update(None, 0.0) is None for _ in range(15))


def test_idle_label_none():
    sm = PredictionSmoother()
    assert all(sm.update("none", 0.99) is None for _ in range(10))
