"""Record hand-sign samples from the webcam.

Run:  python collector/data_collector.py --person P01 --session S1

Keys (click the camera window first):
  N / P   next / previous sign        SPACE  record one burst (3-2-1 countdown, then ~25 frames)
  U       undo the last burst         C      change the condition tag (lighting / distance label)
  Q       save and quit

Only landmark NUMBERS are saved (no images). Output: data/raw/<person>_<session>.csv
Columns: sign_label, person_id, session_id, condition, f0 ... f62   (f0 ... f125 for two hands)
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from utils.camera import open_camera  # noqa: E402
from utils.landmarks import results_to_raw  # noqa: E402

CONDITIONS = ["normal", "bright", "dim", "near", "far", "left", "right", "cluttered"]
META = ["sign_label", "person_id", "session_id", "condition"]


class DataCollector:
    """Recorder logic. The camera loop (`run`) calls `step` once per frame; tests call `step` directly."""

    def __init__(self, person, session, signs=None, burst_size=25, out_dir=None, condition="normal",
                 countdown=3.0, every_nth=2, timeout=25.0):
        self.person, self.session = person, session
        self.signs = list(signs or config.SIGN_LIST)
        self.burst_size, self.countdown, self.every_nth, self.timeout = burst_size, countdown, every_nth, timeout
        self.cond_i = CONDITIONS.index(condition) if condition in CONDITIONS else 0
        self.sign_i = 0
        self.path = Path(out_dir or config.RAW_DIR) / f"{person}_{session}.csv"
        self.n_feat = 63 * config.NUM_HANDS
        self.rows = self._load_existing()      # every row of this file, in order
        self.bursts = []                       # sizes of bursts recorded in THIS run (for undo)
        self.state, self.t_start, self.buf, self.frame_no = "idle", 0.0, [], 0
        self.message = "Press SPACE to record the sign shown above."
        self.quit = False

    # ---------- file handling ----------
    def _load_existing(self):
        if not self.path.exists():
            return []
        with open(self.path, newline="") as f:
            return [r for r in list(csv.reader(f))[1:] if r]

    def _save(self):
        """Write the whole file to a temp file, then swap it in (a crash never leaves a half file)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(META + [f"f{i}" for i in range(self.n_feat)])
            w.writerows(self.rows)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.path)

    # ---------- helpers ----------
    @property
    def sign(self):
        return self.signs[self.sign_i]

    @property
    def condition(self):
        return CONDITIONS[self.cond_i]

    def count(self, sign=None):
        sign = sign or self.sign
        return sum(1 for r in self.rows if r[0] == sign)

    # ---------- keys ----------
    def handle_key(self, key, now):
        k = chr(key).lower() if 0 <= key < 128 else ""
        if self.state != "idle":                 # ignore keys while a burst is running
            if k == "q":
                self.quit = True
            return
        if k == "n":
            self.sign_i = (self.sign_i + 1) % len(self.signs)
        elif k == "p":
            self.sign_i = (self.sign_i - 1) % len(self.signs)
        elif k == "c":
            self.cond_i = (self.cond_i + 1) % len(CONDITIONS)
        elif key == 32:
            self.state, self.t_start, self.buf, self.frame_no = "countdown", now, [], 0
        elif k == "u":
            self.undo()
        elif k == "q":
            self.quit = True

    def undo(self):
        if not self.bursts:
            self.message = "Nothing to undo in this run."
            return
        n = self.bursts.pop()
        del self.rows[-n:]
        self._save()
        self.message = f"Undid the last burst ({n} samples removed)."

    # ---------- one frame ----------
    def step(self, results, key=-1, now=None):
        """Process one camera frame's MediaPipe `results` and one key press. Returns True if a hand is seen."""
        now = time.time() if now is None else now
        raw = results_to_raw(results)
        has_hand = raw is not None
        if key != -1:
            self.handle_key(key, now)
        if self.state == "countdown":
            left = self.countdown - (now - self.t_start)
            if left <= 0:
                self.state, self.t_start, self.frame_no = "capture", now, 0
            else:
                self.message = f"Get ready... {int(left) + 1}"
        elif self.state == "capture":
            self.frame_no += 1
            if has_hand and self.frame_no % self.every_nth == 0:
                self.buf.append(raw)
            self.message = f"Recording {len(self.buf)}/{self.burst_size} - keep the sign, move slightly"
            timed_out = now - self.t_start > self.timeout
            if len(self.buf) >= self.burst_size or timed_out:
                self._finish_burst(timed_out)
        return has_hand

    def _finish_burst(self, timed_out):
        new = [[self.sign, self.person, self.session, self.condition] + [f"{v:.6f}" for v in r] for r in self.buf]
        if new:
            self.rows.extend(new)
            self.bursts.append(len(new))
            self._save()                      # saved after EVERY burst
        self.message = (f"Saved {len(new)} samples of '{self.sign}'." if new
                        else "No hand was seen - nothing saved. Try again.")
        if timed_out and new:
            self.message += " (stopped early: hand not always visible)"
        self.state, self.buf = "idle", []

    # ---------- drawing ----------
    def draw(self, frame, has_hand, results):
        import mediapipe as mp
        for h in getattr(results, "multi_hand_landmarks", None) or []:
            mp.solutions.drawing_utils.draw_landmarks(frame, h, mp.solutions.hands.HAND_CONNECTIONS)
        put = lambda t, y, c=(255, 255, 255), s=0.7: cv2.putText(  # noqa: E731
            frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, s, c, 2)
        put(f"SIGN: {self.sign}", 30, (0, 255, 255), 0.9)
        put(f"{self.person} {self.session}  condition: {self.condition}", 58)
        put(f"saved for this sign: {self.count()}   total: {len(self.rows)}", 84)
        put("HAND DETECTED" if has_hand else "NO HAND", 112, (0, 200, 0) if has_hand else (0, 0, 255))
        put(self.message, frame.shape[0] - 40, (255, 255, 0), 0.6)
        put("N/P sign  SPACE record  U undo  C condition  Q quit", frame.shape[0] - 12, (200, 200, 200), 0.55)
        return frame

    # ---------- main loop ----------
    def run(self, camera_index=0):
        import mediapipe as mp
        hands = mp.solutions.hands.Hands(max_num_hands=config.NUM_HANDS,
                                         min_detection_confidence=config.MP_DETECTION_CONF,
                                         min_tracking_confidence=config.MP_TRACKING_CONF)
        cap = open_camera(camera_index)
        if not cap.isOpened():
            raise SystemExit(f"Camera {camera_index} not found. Close Zoom/Teams/Camera app, or try --camera 1.")
        print(f"Recording for {self.person} {self.session}. File: {self.path}")
        print(f"Signs: {', '.join(self.signs)}")
        try:
            while not self.quit:
                ok, frame = cap.read()
                if not ok:
                    print("Lost the camera feed."); break
                frame = cv2.flip(frame, 1)                                   # same flip as the live app
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # BGR -> RGB
                key = cv2.waitKey(1) & 0xFF
                has_hand = self.step(results, -1 if key == 255 else key)
                cv2.imshow("PSL recorder (click here, then use keys)", self.draw(frame, has_hand, results))
        finally:
            cap.release(); cv2.destroyAllWindows()
            self._save() if self.rows else None
            print(f"Saved {len(self.rows)} rows to {self.path}")
            for s in self.signs:
                print(f"  {s:<14}{self.count(s)}")


def main():
    ap = argparse.ArgumentParser(description="Record PSL hand-sign samples")
    ap.add_argument("--person", required=True, help="e.g. P01 (use a different id for each person)")
    ap.add_argument("--session", required=True, help="e.g. S1 (new session for another day / lighting)")
    ap.add_argument("--camera", type=int, default=0, help="camera index, try 1 if 0 does not work")
    ap.add_argument("--condition", default="normal", choices=CONDITIONS)
    ap.add_argument("--burst", type=int, default=25, help="frames per burst")
    a = ap.parse_args()
    DataCollector(a.person, a.session, burst_size=a.burst, condition=a.condition).run(a.camera)


if __name__ == "__main__":
    main()
