"""Project-wide settings. Change values here only (and note why)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "psl_classifier.pkl"
REPORT_DIR = ROOT / "reports" / "model"

NUM_HANDS = 2                     # 1 -> 63 features, 2 -> 126 features
FEATURE_SPEC_VERSION = "v1.0"
MP_DETECTION_CONF = 0.6
MP_TRACKING_CONF = 0.5

SMOOTH_WINDOW = 10
MIN_VOTES = 7
CONF_THRESHOLD = 0.70
IDLE_LABEL = "none"

SIGN_LIST = ["hello", "what", "help", "sit", "yes","perfect","small","stop","no", "sorry"]  # Sadia finalises (D-2)
