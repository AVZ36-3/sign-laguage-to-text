import csv
from types import SimpleNamespace

import numpy as np

from collector.data_collector import DataCollector

SPACE = 32


def fake_results(seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.2, 0.8, (21, 3))
    lm = [SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in pts]
    return SimpleNamespace(multi_hand_landmarks=[SimpleNamespace(landmark=lm)])


NO_HAND = SimpleNamespace(multi_hand_landmarks=None)


def record_burst(c, t=0.0, hand=True):
    c.step(fake_results() if hand else NO_HAND, SPACE, now=t)       # press SPACE
    t += 3.1
    c.step(fake_results(), -1, now=t)                                # countdown ends
    for i in range(80):
        t += 0.03
        c.step(fake_results(i) if hand else NO_HAND, -1, now=t)
        if c.state == "idle":
            break
    return t


def test_burst_saves_25_rows_to_csv(tmp_path):
    c = DataCollector("P01", "S1", signs=["hello", "none"], out_dir=tmp_path)
    record_burst(c)
    rows = list(csv.reader(open(tmp_path / "P01_S1.csv")))
    assert rows[0][:4] == ["sign_label", "person_id", "session_id", "condition"]
    assert len(rows[0]) == 4 + 63 and len(rows) == 1 + 25
    assert rows[1][:4] == ["hello", "P01", "S1", "normal"]


def test_only_frames_with_a_hand_are_saved(tmp_path):
    c = DataCollector("P01", "S1", signs=["hello"], out_dir=tmp_path, timeout=2.0)
    record_burst(c, hand=False)
    assert c.rows == [] and not (tmp_path / "P01_S1.csv").exists()


def test_undo_removes_last_burst_only(tmp_path):
    c = DataCollector("P01", "S1", signs=["hello", "water"], out_dir=tmp_path)
    t = record_burst(c)
    c.step(NO_HAND, ord("n"), now=t)                                 # next sign
    record_burst(c, t + 1)
    assert len(c.rows) == 50
    c.step(NO_HAND, ord("u"), now=t + 50)
    assert len(c.rows) == 25 and all(r[0] == "hello" for r in c.rows)
    assert len(list(csv.reader(open(tmp_path / "P01_S1.csv")))) == 26


def test_keys_next_prev_condition_and_existing_file_reload(tmp_path):
    c = DataCollector("P01", "S1", signs=["a", "b", "c"], out_dir=tmp_path)
    c.step(NO_HAND, ord("n"), now=0); assert c.sign == "b"
    c.step(NO_HAND, ord("p"), now=0); c.step(NO_HAND, ord("p"), now=0); assert c.sign == "c"
    c.step(NO_HAND, ord("c"), now=0); assert c.condition == "bright"
    record_burst(c)
    again = DataCollector("P01", "S1", signs=["a", "b", "c"], out_dir=tmp_path)   # restart: data kept
    assert len(again.rows) == 25
    again.step(NO_HAND, ord("u"), now=0)                                           # cannot undo an old run
    assert len(again.rows) == 25


def test_recorded_rows_normalize_like_the_app(tmp_path):
    from utils.landmarks import extract_features, normalize
    c = DataCollector("P01", "S1", signs=["hello"], out_dir=tmp_path)
    record_burst(c)
    saved = np.array(c.rows[0][4:], dtype=float)
    live = extract_features(fake_results(1))                          # the live-app path gives the same shape
    assert normalize(saved).shape == live.shape == (63,)
