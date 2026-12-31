"""Single source of truth for features (spec v1.0).

normalize(raw): subtract wrist (landmark 0), divide by the 0->9 distance in x/y,
reject (None) if scale < 1e-6. Hands are ordered by wrist x (left-most first),
zero-filled if one is missing.
"""
import numpy as np

import config

N_POINTS = 21
HAND_LEN = N_POINTS * 3


def _order_hands(chunks, num_hands):
    """Sort present hands by wrist x, keep at most num_hands, zero-fill the rest."""
    present = sorted((c for c in chunks if np.any(c)), key=lambda c: c[0])[:num_hands]
    while len(present) < num_hands:
        present.append(np.zeros(HAND_LEN))
    return present


def results_to_raw(results, num_hands=None):
    """MediaPipe (legacy solutions API) results -> raw vector, or None if no hand."""
    num_hands = num_hands or config.NUM_HANDS
    hands = getattr(results, "multi_hand_landmarks", None)
    if not hands:
        return None
    chunks = [
        np.array([[p.x, p.y, p.z] for p in h.landmark], dtype=float).ravel() for h in hands
    ]
    return np.concatenate(_order_hands(chunks, num_hands))


def _normalize_hand(hand):
    pts = hand.reshape(N_POINTS, 3)
    pts = pts - pts[0]
    scale = np.linalg.norm(pts[9][:2])
    if scale < 1e-6:
        return None
    return (pts / scale).ravel()


def normalize(raw, num_hands=None):
    """Raw vector (63 or 126) -> normalized vector, or None (no hand / zero scale)."""
    if raw is None:
        return None
    raw = np.asarray(raw, dtype=float).ravel()
    if raw.size % HAND_LEN != 0:
        raise ValueError(f"raw length must be a multiple of {HAND_LEN}, got {raw.size}")
    n = num_hands or raw.size // HAND_LEN
    chunks = [raw[i * HAND_LEN:(i + 1) * HAND_LEN] for i in range(raw.size // HAND_LEN)]
    if not any(np.any(c) for c in chunks):
        return None
    out = []
    for hand in _order_hands(chunks, n):
        if not np.any(hand):
            out.append(np.zeros(HAND_LEN))
            continue
        norm = _normalize_hand(hand)
        if norm is None:
            return None
        out.append(norm)
    return np.concatenate(out)


def extract_features(results):
    """Live-app path: normalize(results_to_raw(results))."""
    return normalize(results_to_raw(results))
