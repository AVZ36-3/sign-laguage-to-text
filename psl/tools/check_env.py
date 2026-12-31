"""Check that this PC is ready.  Run:  python tools/check_env.py"""
import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
bad = 0


def line(ok, name, detail=""):
    global bad
    bad += (ok is False)
    tag = {True: "[ OK ]", False: "[FAIL]", None: "[WARN]"}[ok]
    print(f"{tag} {name:<22}{detail}")


v = sys.version_info
line(v[:2] in [(3, 10), (3, 11), (3, 12)], "Python", f"{platform.python_version()} (use 3.10 or 3.11; 3.12 works with mediapipe 0.10.18)")
for mod in ["numpy", "pandas", "sklearn", "joblib", "cv2", "django", "pytest"]:
    try:
        m = importlib.import_module(mod)
        line(True, mod, getattr(m, "__version__", ""))
    except Exception as e:
        line(False, mod, f"{type(e).__name__}: {e}  -> pip install -r requirements.txt")

try:
    import mediapipe as mp
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        mp.solutions.hands.Hands(max_num_hands=1).close()
        line(True, "mediapipe hands", f"{mp.__version__} (legacy mp.solutions API present)")
    else:
        line(False, "mediapipe hands", f"{mp.__version__} has no mp.solutions. Run: pip install mediapipe==0.10.18")
except Exception as e:
    line(False, "mediapipe", f"{type(e).__name__}: {e}")

try:
    import config
    line(True, "config.py", f"{len(config.SIGN_LIST)} signs, NUM_HANDS={config.NUM_HANDS}")
    line(config.MODEL_PATH.exists() or None, "trained model",
         "found" if config.MODEL_PATH.exists() else "not trained yet (run: python train_model.py)")
except Exception as e:
    line(False, "config.py", str(e))

try:
    from utils.camera import open_camera
    cap = open_camera(0)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    line(True if ok else None, "webcam (index 0)", "frame read" if ok else "not available - try --camera 1, close Zoom/Teams")
except Exception as e:
    line(None, "webcam", f"{type(e).__name__}: {e}")

line(None, "speech", "spoken by your browser (Chrome or Edge); nothing to install")

print("\nAll required checks passed." if not bad else f"\n{bad} required check(s) FAILED - fix them first.")
