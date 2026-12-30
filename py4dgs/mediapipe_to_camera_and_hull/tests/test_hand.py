"""Hand fit against a known hand: python tests/test_hand.py [seed]

A moving hand (still, then quick finger waves, then a forearm twist) is seen by
four cameras with MediaPipe-like errors. The true hand is deliberately less
tidy than the model (the palm cups, fingers are not exactly planar)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mp4dgs_hand as H                                                   # noqa: E402
import mp4dgs_skeleton as sk                                              # noqa: E402

FPS, T = 30, 120
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]


class Cameras:
    def __init__(self):
        self.names, self.f, self.centre = [], np.full(4, 1600.0), np.tile([540.0, 960.0], (4, 1))
        self.R, self.t = [], []
        for name, azimuth, elevation in (("front", 0, 10), ("low", 5, -20),
                                         ("left", 45, 20), ("right", -45, 30)):
            a, e = np.radians(azimuth), np.radians(elevation)
            where = 1.7 * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
            z = -where / 1.7
            x = np.cross(z, [0, 1, 0])
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(z, x), z])
            self.names.append(name)
            self.R.append(R)
            self.t.append(-R @ where)

    def px(self, c):
        return 1.0

    def project(self, c, X):
        Xc = X @ self.R[c].T + self.t[c]
        return Xc[..., :2] / Xc[..., 2:] * self.f[c] + self.centre[c], Xc[..., 2]


def truth(rng):
    """(T,21,3) a right hand, and the frames of each phase"""
    deg = np.pi / 180
    base = np.array([[0, 0, 0], [-.028, .026, .012], [-.026, .090, 0], [-.003, .093, 0],
                     [.019, .087, 0], [.038, .076, 0]])
    lengths = [[.040, .025, .022], [.044, .029, .023], [.041, .027, .023], [.032, .021, .022]]
    out = np.zeros((T, 21, 3))
    tilt = rng.normal(0, 4 * deg, (4, 2))                       # joints slightly off the plane
    for t in range(T):
        s = t / FPS
        wave = np.clip((s - 1.2) * 4, 0, 1) * np.clip((2.4 - s) * 4, 0, 1)
        twist = 70 * deg * np.sin(2 * np.pi * 2.5 * (s - 2.8)) if 2.8 <= s < 3.6 else 0.0
        cup = 8 * deg * np.sin(2 * np.pi * 0.7 * s)
        palm = base.copy()
        for k in (4, 5):
            palm[k, 2] += np.sin(cup * (k - 3)) * abs(palm[k, 0])
        P = np.zeros((21, 3))
        P[H.PALM] = palm
        for i, m in enumerate(H.FINGERS):
            d = palm[2 + i] / np.linalg.norm(palm[2 + i])
            side = np.cross(d, [0, 0, 1.0])
            phase = 2 * np.pi * 4 * s - i * 1.4
            bend = np.array([20, 30, 20]) * deg + wave * np.array([25, 20, 12]) * deg * np.sin(phase)
            total, p = 0.0, palm[2 + i]
            for j in range(3):
                total += bend[j]
                u = np.cos(total) * d + np.sin(total) * np.array([0, 0, 1.0])
                if j:
                    u = u + np.tan(tilt[i, j - 1]) * side
                p = p + lengths[i][j] * u / np.linalg.norm(u)
                P[m + 1 + j] = p
        p = palm[1]
        for j, (u, n) in enumerate(zip(([-.6, .7, .35], [-.45, .85, .25], [-.3, .9, .3]),
                                       (.032, .030, .025))):
            p = p + n * np.array(u) / np.linalg.norm(u)
            P[2 + j] = p
        yaw = 25 * deg * np.sin(2 * np.pi * 0.4 * s)
        R = H._rodrigues(np.array([0, twist, 0])) @ H._rodrigues(np.array([0, 0, yaw]))
        out[t] = P @ R.T + [0.1 * np.sin(2 * np.pi * 0.5 * s), 0.02 * s, 0.1]
    stamps = np.arange(T) / FPS
    phases = {"still": stamps < 1.1, "finger waves": (stamps >= 1.35) & (stamps < 2.3),
              "forearm twist": (stamps >= 2.8) & (stamps < 3.6)}
    return out, stamps * 1000, phases


def observe(cams, X, rng):
    views = [[] for _ in X]
    bias2 = rng.normal(0, 2.5, (4, 21, 2))                      # steady per camera errors
    bias3 = rng.normal(0, .004, (4, 21, 3))
    for c in range(4):
        uv, _ = cams.project(c, X)
        for t in range(len(X)):
            moving = np.linalg.norm(uv[min(t + 1, len(X) - 1)] - uv[max(t - 1, 0)], axis=1)
            noise = 3.0 + 0.15 * moving[:, None]                # blur
            u = uv[t] + bias2[c] + rng.normal(0, 1, (21, 2)) * noise
            local = (X[t] - X[t].mean(0)) @ cams.R[c].T + bias3[c]
            local += rng.normal(0, 1, (21, 3)) * [.003, .003, .010]     # depth is worst
            if rng.random() < 0.04:                             # one finger misread
                m = rng.choice(H.FINGERS)
                u[m + 1:m + 4] += rng.normal(0, 15, 2)
                local[m + 1:m + 4] += rng.normal(0, .015, 3)
            views[t].append((c, u, local @ cams.R[c], None, 1.0))
    return views


def rough_fits(cams, X, views, rng):
    bones = [(b, float(np.linalg.norm(X[0, b[0]] - X[0, b[1]]) * rng.normal(1, .05)))
             for b in BONES]
    anchors = X[:, 0] + rng.normal(0, .004, (len(X), 3))
    rough = np.stack([sk.fit_reliable(cams, views[t], 40, 60, anchor_index=0, anchor=anchors[t],
                                      bones=bones, sigma_shape=.02, sigma_px=5.0)[0]
                      for t in range(len(X))])
    return rough, anchors, dict(bones)


def score(true, got, phases):
    a, b = true - true[:, :1], got - got[:, :1]
    lines = {}
    for name, m in phases.items():
        err = np.linalg.norm(a - b, axis=2)[m].mean() * 1000
        jitter = np.linalg.norm(np.diff(a - b, 2, axis=0), axis=2)[m[1:-1]].mean() * 1000
        ta, tb = a[m] - a[m].mean(0), b[m] - b[m].mean(0)
        kept = float((ta * tb).sum() / (ta * ta).sum()) if name != "still" else np.nan
        lines[name] = (err, jitter, kept)
    return lines


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    cams = Cameras()
    X, stamps, phases = truth(rng)
    views = observe(cams, X, rng)
    rough, anchors, bones = rough_fits(cams, X, views, rng)
    model = H.fit_sequence(cams, H.Hand(rough, bones, "right"), rough, views, anchors, 1000 / FPS)
    for label, got in (("per frame fit", rough), ("anatomical fit", model)):
        for name, (err, jitter, kept) in score(X, got, phases).items():
            extra = "" if np.isnan(kept) else f"   motion recovered {kept:.2f}"
            print(f"{label:16s}{name:15s}error {err:5.1f} mm   jitter {jitter:5.1f} mm{extra}")
