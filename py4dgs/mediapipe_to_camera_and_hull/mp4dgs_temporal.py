"""Per-camera time-series processing: clock offsets, left/right consistency,
glitch down-weighting and noise statistics. Works on `Track` arrays."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

N_JOINT = 75
GROUP_SLICES = (slice(0, 33), slice(33, 54), slice(54, 75))
_odd = lambda a, b: [(i, i + 1) for i in range(a, b, 2)]
# label groups that MediaPipe can confuse independently: (left, right) index pairs
LR_GROUPS = {
    "torso": [(11, 12), (23, 24)],
    "arms": _odd(13, 23) + [(33 + k, 54 + k) for k in range(21)],
    "legs": _odd(25, 33),
    "head": [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
}


@dataclass
class Track:
    ts: np.ndarray       # (T,) ms
    uv: np.ndarray       # (T,75,2) px
    conf: np.ndarray     # (T,75)
    world: np.ndarray    # (T,75,3)
    face: list
    masks: list


def swap_group(arrays, pairs):
    """exchange left/right in place; arrays are indexed [joint, ...]"""
    l, r = np.array(pairs).T
    for a in arrays:
        a[l], a[r] = a[r].copy(), a[l].copy()


def repair_left_right(tr: Track, min_px=25.0):
    """Keep labels continuous over time within one camera, then adopt whichever
    labelling MediaPipe used in the majority of frames. Returns swaps per group."""
    counts = {}
    for name, pairs in LR_GROUPS.items():
        l, r = np.array(pairs[:5] if name == "arms" else pairs).T
        idx, other = np.r_[l, r], np.r_[r, l]
        flipped = np.zeros(len(tr.ts), bool)
        ref, ref_ok = tr.uv[0].copy(), tr.conf[0] > 0.3
        for t in range(1, len(tr.ts)):
            ok = ref_ok[idx] & (tr.conf[t][idx] > 0.3) & (tr.conf[t][other] > 0.3) & ref_ok[other]
            if ok.any():
                keep = np.median(np.linalg.norm(tr.uv[t][idx] - ref[idx], axis=1)[ok])
                swap = np.median(np.linalg.norm(tr.uv[t][other] - ref[idx], axis=1)[ok])
                flipped[t] = keep > min_px and swap < 0.5 * keep
            cur, cconf = tr.uv[t].copy(), tr.conf[t].copy()
            if flipped[t]:
                swap_group([cur, cconf], pairs)
            seen = cconf > 0.3
            ref[seen], ref_ok = cur[seen], ref_ok | seen
        if flipped.mean() > 0.5:
            flipped = ~flipped
        for t in np.nonzero(flipped)[0]:
            swap_group([tr.uv[t], tr.conf[t], tr.world[t]], pairs)
        counts[name] = int(flipped.sum())
    return counts


def downweight_glitches(tr: Track, window=7, k=5.0, floor_px=20.0):
    """joints that jump away from their running median lose confidence
    (width collapse, limbs snapping onto the other side, occlusion guesses).
    Records without a detection are ignored."""
    total, n = 0.0, 0
    for sl in GROUP_SLICES:
        rows = np.nonzero(tr.conf[:, sl].max(1) > 0)[0]
        if len(rows) < window:
            continue
        uv = tr.uv[rows][:, sl]
        med = median_filter(uv, size=(window, 1, 1), mode="nearest")
        dev = np.linalg.norm(uv - med, axis=2)
        long = max(np.ptp(uv[..., 1]), floor_px)        # resolution independent floor
        scale = np.maximum(k * 1.4826 * np.median(dev, axis=0), min(floor_px, 0.02 * long))
        w = 1 / (1 + (dev / scale) ** 4)
        tr.conf[rows, sl] *= w
        total, n = total + (w < 0.5).sum(), n + w.size
    return float(total / max(n, 1))


def period(tr: Track):
    """typical time between records, ms (dropped records do not bias it)"""
    if len(tr.ts) < 2:
        return 1000 / 30
    d = np.diff(tr.ts)
    d = d[d > 0]
    typical = np.median(d)
    return float(d[d < 1.5 * typical].mean())


def timeline(ref: Track, fps=None):
    """uniform output timestamps covering the reference camera's clip"""
    if len(ref.ts) < 2:
        return ref.ts.copy()
    dt = 1000 / fps if fps else period(ref)
    return ref.ts[0] + dt * np.arange(int(round((ref.ts[-1] - ref.ts[0]) / dt)) + 1)


def segments(stamps):
    """index runs without time gaps"""
    t = np.asarray(stamps, float)
    if len(t) < 2:
        return [np.arange(len(t))]
    d = np.diff(t)
    return np.split(np.arange(len(t)), np.nonzero(d > 1.5 * np.median(d))[0] + 1)


def _signals(tr: Track):
    """roughly view independent motion signals"""
    uv, W = tr.uv, tr.world
    torso = np.linalg.norm(uv[:, [11, 12]].mean(1) - uv[:, [23, 24]].mean(1), axis=1)
    torso = np.maximum(torso, 1.0)
    out = {}
    for side, (s, e, w) in enumerate(((11, 13, 15), (12, 14, 16))):
        a, b = W[:, s] - W[:, e], W[:, w] - W[:, e]
        cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
        out[f"elbow{side}"] = (np.arccos(np.clip(cos, -1, 1)), tr.conf[:, [s, e, w]].min(1), 0.15)
        out[f"wrist{side}"] = ((uv[:, w, 1] - uv[:, s, 1]) / torso, tr.conf[:, [s, w]].min(1), 0.08)
    return out


def estimate_offset(ref: Track, other: Track, max_ms, step_ms=2.0):
    """offset such that other(t + offset) matches ref(t), searched within
    +-max_ms. Returns (offset_ms, correlation, hit_search_limit); the offset is 0
    when the motion is too small or too different to tell."""
    a, b = _signals(ref), _signals(other)
    lags = np.arange(-np.floor(max_ms / step_ms), np.floor(max_ms / step_ms) + 1) * step_ms
    rows_a = ref.conf[:, :33].max(1) > 0
    rows_b = other.conf[:, :33].max(1) > 0
    ta, tb = ref.ts[rows_a], other.ts[rows_b]
    if len(ta) < 20 or len(tb) < 20:
        return 0.0, 0.0, False
    dt = period(other)
    total, weight = np.zeros(len(lags)), 0.0
    for key, (sa, ca, min_std) in a.items():
        sb, cb, _ = b[key]
        sa, sb = sa[rows_a], sb[rows_b]
        if (np.median(ca[rows_a]) < 0.5 or np.median(cb[rows_b]) < 0.5
                or sa.std() < min_std or sb.std() < min_std):
            continue
        curve = np.zeros(len(lags))
        for i, lag in enumerate(lags):
            tq = ta + lag
            j = np.clip(np.searchsorted(tb, tq), 1, len(tb) - 1)
            near = np.minimum(np.abs(tb[j] - tq), np.abs(tb[j - 1] - tq))
            m = near <= dt                              # never bridge a dropout
            if m.sum() > 15:
                curve[i] = np.corrcoef(sa[m], np.interp(tq[m], tb, sb))[0, 1]
        w = max(np.nanmax(curve), 0) ** 8
        total += w * np.nan_to_num(curve)
        weight += w
    if weight < 0.2:
        return 0.0, 0.0, False
    total /= weight
    i = int(np.argmax(total))
    if total[i] < 0.85 or total[i] - total[len(lags) // 2] < 0.003:
        return 0.0, float(total[i]), False
    return float(lags[i]), float(total[i]), bool(i in (0, len(lags) - 1))


def resample(tr: Track, times, max_gap_frames):
    """Landmarks at `times`. Interpolates between detections that are at most
    `max_gap_frames` missing frames apart; otherwise the group stays empty.
    Also returns the nearest record index (-1 where there is none)."""
    T, dt = len(times), period(tr)
    idx = np.full(T, -1)
    uv, conf, world = np.zeros((T, N_JOINT, 2)), np.zeros((T, N_JOINT)), np.zeros((T, N_JOINT, 3))
    nearest = np.clip(np.searchsorted(tr.ts, times), 1, max(len(tr.ts) - 1, 1))
    for k, t in enumerate(times):
        j = min(nearest[k], len(tr.ts) - 1)
        j = j - 1 if j and abs(tr.ts[j - 1] - t) <= abs(tr.ts[j] - t) else j
        if abs(tr.ts[j] - t) <= 0.6 * dt:
            idx[k] = j
    for sl in GROUP_SLICES:                  # pose and each hand drop out separately
        rows = np.nonzero(tr.conf[:, sl].max(1) > 0)[0]
        if not len(rows):
            continue
        ts = tr.ts[rows]
        for k, t in enumerate(times):
            j = int(np.searchsorted(ts, t))
            lo, hi = rows[max(j - 1, 0)], rows[min(j, len(rows) - 1)]
            if tr.ts[lo] <= t <= tr.ts[hi] and tr.ts[hi] - tr.ts[lo] <= (max_gap_frames + 1.5) * dt:
                a = 0.0 if hi == lo else (t - tr.ts[lo]) / (tr.ts[hi] - tr.ts[lo])
                uv[k, sl] = (1 - a) * tr.uv[lo, sl] + a * tr.uv[hi, sl]
                world[k, sl] = (1 - a) * tr.world[lo, sl] + a * tr.world[hi, sl]
                conf[k, sl] = np.minimum(tr.conf[lo, sl], tr.conf[hi, sl])
            else:
                n = lo if abs(tr.ts[lo] - t) <= abs(tr.ts[hi] - t) else hi
                if abs(tr.ts[n] - t) <= 0.6 * dt:
                    uv[k, sl], world[k, sl], conf[k, sl] = tr.uv[n, sl], tr.world[n, sl], tr.conf[n, sl]
    return uv, conf, world, idx


def jitter(x, runs):
    """white-noise sigma per element from second differences (ignores smooth
    motion); `runs` are gap free index ranges"""
    d2 = [x[r][2:] - 2 * x[r][1:-1] + x[r][:-2] for r in runs if len(r) >= 3]
    if not d2:
        return np.full(x.shape[1:], np.nan)
    return 1.4826 * np.nanmedian(np.abs(np.concatenate(d2)), axis=0) / np.sqrt(6)


def smooth(X, runs, window=5):
    """median then binomial filter over time, never across gaps; NaNs stay NaN"""
    out = X.copy()
    for r in runs:
        if len(r) < window:
            continue
        nan = ~np.isfinite(X[r])
        Y = median_filter(np.nan_to_num(X[r]), size=(window, 1, 1), mode="nearest")
        P = np.pad(Y, ((2, 2), (0, 0), (0, 0)), mode="edge")
        Y = sum(w * P[i:i + len(r)] for i, w in enumerate(np.array([1, 4, 6, 4, 1]) / 16))
        Y[nan] = np.nan
        out[r] = Y
    return out
