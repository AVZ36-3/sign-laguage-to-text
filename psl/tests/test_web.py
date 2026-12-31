"""Tests of the Django web layer: the same pipeline as the old app, driven with fake hands (no webcam)."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from django.test import Client

import config
from model.model_trainer import PSLClassifier
from recognizer import views
from recognizer.engine import Engine
from utils.landmarks import normalize

RNG = np.random.default_rng(0)
PROTOS = {s: RNG.uniform(-0.15, 0.15, (21, 3)) for s in ["a", "b", "none"]}


def hand(sign, jitter=0.004):
    pts = PROTOS[sign] + RNG.normal(0, jitter, (21, 3)) + [0.5, 0.5, 0]
    return SimpleNamespace(landmark=[SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in pts])


def jpeg(w=160, h=120):
    return cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))[1].tobytes()


class FakeHands:
    def __init__(self):
        self.next = None

    def process(self, rgb):
        return SimpleNamespace(multi_hand_landmarks=self.next)


@pytest.fixture
def web(tmp_path, monkeypatch):
    """A client + an engine with a tiny real model and a fake clock and fake hands."""
    X, y = [], []
    for s in PROTOS:
        for _ in range(40):
            raw = np.concatenate([[p.x, p.y, p.z] for p in hand(s).landmark])
            X.append(normalize(raw)); y.append(s)
    PSLClassifier("knn").train(np.array(X), np.array(y)).save(tmp_path / "psl_classifier.pkl")
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "psl_classifier.pkl")
    t = [1000.0]
    eng = Engine(clock=lambda: t[0], hands=FakeHands())
    monkeypatch.setattr(views, "ENGINE", eng)
    return SimpleNamespace(client=Client(), eng=eng, t=t)


def post(web, hands, cid="t1", thr=0.7, win=10, body=None, step=0.05):
    web.t[0] += step
    web.eng._hands.next = hands
    return web.client.post(f"/api/frame/?cid={cid}&thr={thr}&win={win}", data=jpeg() if body is None else body,
                           content_type="image/jpeg")


def test_index_page_and_csrf_cookie(web):
    r = web.client.get("/")
    assert r.status_code == 200 and b"PSL Sign Recognizer" in r.content and b"Start" in r.content
    assert "csrftoken" in r.cookies


def test_status_with_and_without_model(web, monkeypatch, tmp_path):
    d = web.client.get("/api/status/").json()
    assert d["stub"] is False and set(d["classes"]) == {"a", "b"}          # 'none' is hidden
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.pkl")
    monkeypatch.setattr(views, "ENGINE", Engine(hands=FakeHands()))
    d = web.client.get("/api/status/").json()
    assert d["stub"] is True and "not trained" in d["reason"]


def test_sign_becomes_one_word_once(web):
    words, sentence = [], ""
    for _ in range(40):                                  # 40 frames x 0.05 s = 2 s of holding sign 'a'
        d = post(web, [hand("a")]).json()
        assert d["ok"] and d["hand"] and len(d["landmarks"][0]) == 21
        if d["new_word"]:
            words.append(d["new_word"])
        sentence = d["sentence"]
    assert words == ["a"] and sentence == "A"


def test_two_signs_in_a_row_make_a_sentence(web):
    for sign in ["a", "b"]:
        for _ in range(40):
            d = post(web, [hand(sign)]).json()
    assert d["sentence"] == "A b"


def test_no_hand_message_and_idle_sign_never_a_word(web):
    d = post(web, None).json()
    assert d["hand"] is False and d["message"] == "No hand detected" and d["landmarks"] == []
    for _ in range(40):
        d = post(web, [hand("none")]).json()
    assert d["sentence"] == ""


def test_bad_picture_gives_clear_400(web):
    r = post(web, None, body=b"this is not a jpeg")
    assert r.status_code == 400 and r.json()["ok"] is False and "picture" in r.json()["error"]


def test_clear_and_undo(web):
    for sign in ["a", "b"]:
        for _ in range(40):
            post(web, [hand(sign)])
    assert web.client.post("/api/action/undo/?cid=t1").json()["sentence"] == "A"
    assert web.client.post("/api/action/clear/?cid=t1").json()["sentence"] == ""
    assert web.client.post("/api/action/explode/?cid=t1").status_code == 400


def test_each_browser_page_has_its_own_sentence(web):
    for _ in range(40):
        post(web, [hand("a")], cid="one")
    assert post(web, None, cid="two").json()["sentence"] == ""


def test_csrf_token_is_required():
    r = Client(enforce_csrf_checks=True).post("/api/frame/?cid=x", data=jpeg(), content_type="image/jpeg")
    assert r.status_code == 403


def test_wrong_number_of_hands_setting_explained(web, tmp_path, monkeypatch):
    PSLClassifier("knn").train(RNG.normal(size=(30, 126)), np.array(["a", "b", "none"] * 10)).save(tmp_path / "two.pkl")
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "two.pkl")
    eng = Engine(hands=FakeHands())
    monkeypatch.setattr(views, "ENGINE", eng)
    eng._hands.next = [hand("a")]
    r = web.client.post("/api/frame/?cid=z", data=jpeg(), content_type="image/jpeg")
    assert r.status_code == 400 and "NUM_HANDS" in r.json()["error"]


def test_get_not_allowed_on_api(web):
    assert web.client.get("/api/frame/").status_code == 405
