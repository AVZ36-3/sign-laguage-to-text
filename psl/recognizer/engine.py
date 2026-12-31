"""The recognition engine behind the web page: the SAME steps as the recorder and the old Streamlit app.

    camera picture (JPEG from the browser) -> flip left-right -> BGR to RGB -> MediaPipe finds the hand
    -> extract_features (shared normalization) -> model.predict -> smoother (7 of 10) -> sentence builder.
"""
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from interface.sentence_builder import SentenceBuilder  # noqa: E402
from model.stub import StubClassifier  # noqa: E402
from utils.landmarks import extract_features  # noqa: E402
from utils.smoother import PredictionSmoother  # noqa: E402


class EngineError(Exception):
    """A problem the user can fix; the message is shown on the page."""


class ClientState:
    """Everything that belongs to ONE open browser page: its smoother, its sentence and its settings."""

    def __init__(self, thr, win):
        self.win = win
        self.smoother = PredictionSmoother(win, max(1, round(0.7 * win)), thr, config.IDLE_LABEL)
        self.builder = SentenceBuilder()
        self.last_seen = time.time()


class Engine:
    def __init__(self, clock=time.time, hands=None):
        self.clock = clock
        self._hands = hands
        self.lock = threading.Lock()
        self.model, self.stub_reason = None, None
        self.clients = {}

    # ---------- model ----------
    def load_model(self):
        """Load the trained model once. Falls back to the fake one with a reason shown on the page."""
        if self.model is not None:
            return
        if not Path(config.MODEL_PATH).exists():
            self.model, self.stub_reason = StubClassifier(), "Model file missing - you have not trained yet"
            return
        try:
            from model.model_trainer import PSLClassifier
            self.model, self.stub_reason = PSLClassifier.load(config.MODEL_PATH), None
        except Exception as e:  # e.g. scikit-learn version differs from the PC that trained it
            self.model, self.stub_reason = StubClassifier(), f"Model could not be loaded ({type(e).__name__}: {e})"

    @property
    def is_stub(self):
        return self.stub_reason is not None

    @property
    def classes(self):
        """The signs the loaded model knows (without the idle 'none' class)."""
        meta = getattr(self.model, "meta", None) or {}
        return [c for c in meta.get("classes", []) if c != config.IDLE_LABEL]

    # ---------- MediaPipe ----------
    @property
    def hands(self):
        if self._hands is None:
            import mediapipe as mp
            self._hands = mp.solutions.hands.Hands(
                max_num_hands=config.NUM_HANDS,
                min_detection_confidence=config.MP_DETECTION_CONF,
                min_tracking_confidence=config.MP_TRACKING_CONF)
        return self._hands

    # ---------- per-page state ----------
    def client(self, cid, thr=None, win=None):
        thr = config.CONF_THRESHOLD if thr is None else min(0.99, max(0.30, thr))
        win = config.SMOOTH_WINDOW if win is None else min(20, max(3, int(win)))
        now = time.time()
        for k in [k for k, v in self.clients.items() if now - v.last_seen > 600]:
            del self.clients[k]                      # forget pages that were closed
        st = self.clients.get(cid)
        if st is None or st.win != win:
            old = st.builder if st else None
            st = ClientState(thr, win)
            if old:
                st.builder = old                     # changing the window keeps the sentence
            self.clients[cid] = st
        st.smoother.min_conf = thr
        st.last_seen = now
        return st

    def action(self, cid, name):
        st = self.client(cid)
        if name == "clear":
            st.builder.clear()
            st.smoother.reset()
        elif name == "undo":
            st.builder.undo()
        elif name != "state":
            raise EngineError(f"Unknown action '{name}'")
        return st.builder.text

    # ---------- one camera picture ----------
    def process(self, cid, jpeg, thr=None, win=None):
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise EngineError("The picture could not be read.")
        frame = cv2.flip(frame, 1)                                   # same flip as the recorder
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)                 # OpenCV is BGR, MediaPipe wants RGB
        with self.lock:
            self.load_model()
            st = self.client(cid, thr, win)
            res = self.hands.process(rgb)
            feats = extract_features(res)
            if feats is None:
                label, conf = None, 0.0
                stable = st.smoother.update(None, 0.0)
            else:
                try:
                    label, conf = self.model.predict(feats)
                except ValueError as e:
                    raise EngineError(f"{e}. Set NUM_HANDS in config.py to the value you used when recording, "
                                      "then train again and restart the server.")
                stable = st.smoother.update(label, conf)
            st.builder.update(stable, self.clock())
            word = st.builder.pop_new_word()
            hands = [[[float(p.x), float(p.y)] for p in h.landmark]
                     for h in (getattr(res, "multi_hand_landmarks", None) or [])]
            if feats is None:
                msg = "No hand detected"
            elif conf < st.smoother.min_conf:
                msg = "Low confidence - hold the sign steadier or closer"
            else:
                msg = ""
            return {"ok": True, "hand": feats is not None, "label": label, "confidence": round(float(conf), 3),
                    "stable": stable, "sentence": st.builder.text, "new_word": word.replace("_", " ") if word else None,
                    "landmarks": hands, "message": msg, "stub": self.is_stub}
