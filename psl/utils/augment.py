"""Augmentation: rotation about wrist + small tilt + Gaussian noise. Use ONLY on training folds."""
import numpy as np


def _rot(ax, deg):
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    if ax == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if ax == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def augment_batch(X, y, n_copies=3, seed=0, rot_deg=15, tilt_deg=10, sigma=0.01):
    """Return originals plus n_copies augmented copies of every sample."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    pts = X.reshape(len(X), -1, 3)
    Xs, ys = [X], [y]
    for _ in range(n_copies):
        out = np.empty_like(pts)
        for i, p in enumerate(pts):
            R = (_rot("z", rng.uniform(-rot_deg, rot_deg))
                 @ _rot("x", rng.uniform(-tilt_deg, tilt_deg))
                 @ _rot("y", rng.uniform(-tilt_deg, tilt_deg)))
            q = p @ R.T + rng.normal(0, sigma, p.shape)
            for h in range(0, len(q), 21):          # keep each wrist at the origin
                q[h] = 0.0
            out[i] = q
        Xs.append(out.reshape(len(X), -1))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)
