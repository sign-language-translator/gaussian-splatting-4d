#!/usr/bin/env python3
"""
mp4dgs: estimate 4D-Gaussian-Splatting initialisation data from per-camera
MediaPipe Holistic outputs (pose image + world landmarks, hands, face, seg mask).

ONLY the landmark JSONs are used to align time, find the cameras and carve the
hull. Videos are read solely to colour the points and to export training images.

Assumptions: static cameras, roughly synchronised (a few frames); one person;
pinhole cameras, principal point at the image centre, no lens distortion.
Cameras may differ in resolution and frame rate.

Conventions
  camera : OpenCV (x right, y down, z forward);  x_cam = R @ X_world + t
  world  : metres, right handed, Y UP, origin at the median hip centre,
           +Z points horizontally towards the reference ("front") camera.

Usage
  python mp4dgs.py --inputs scene/*.json --videos scene/*.mp4 --out out
Camera names come from metadata "description" or the file name. Words in the name
(front, back, left, right, high, low) are used as rough pose hints; left/right are
the SUBJECT's sides. Videos are paired to inputs by that name.
  python mp4dgs.py ... --scale-cam-dist front right 1.85
Each input file may hold one record, a JSON list of records, or JSON lines.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import mp4dgs_temporal as tmp
from mp4dgs_height import scene_name
from mp4dgs_skeleton import export_skeleton

N_POSE, N_HAND = 33, 21
LH, RH = slice(33, 54), slice(54, 75)     # hands appended after the pose joints
N_JOINT = 75

POSE_NAMES = ("nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye "
              "right_eye_outer left_ear right_ear mouth_left mouth_right left_shoulder "
              "right_shoulder left_elbow right_elbow left_wrist right_wrist left_pinky "
              "right_pinky left_index right_index left_thumb right_thumb left_hip right_hip "
              "left_knee right_knee left_ankle right_ankle left_heel right_heel "
              "left_foot_index right_foot_index").split()

# name, joint a, joint b, capsule radius (m). A joint may be a tuple (= mean).
BONES = [
    ("head", (7, 8), 0, .13), ("neck", (11, 12), (7, 8), .09),
    ("torso", (11, 12), (23, 24), .20), ("shoulders", 11, 12, .11), ("hips", 23, 24, .15),
    ("torso_left", 11, 23, .13), ("torso_right", 12, 24, .13),
    ("l_upper_arm", 11, 13, .085), ("l_forearm", 13, 15, .065), ("l_hand", 15, 19, .07),
    ("r_upper_arm", 12, 14, .085), ("r_forearm", 14, 16, .065), ("r_hand", 16, 20, .07),
    ("l_thigh", 23, 25, .12), ("l_shin", 25, 27, .085), ("l_foot", 27, 31, .08),
    ("r_thigh", 24, 26, .12), ("r_shin", 26, 28, .085), ("r_foot", 28, 32, .08),
]
# rigid segments used as length priors
RIGID = [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28), (7, 8), (27, 31), (28, 32)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
              (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]



# how much each landmark is trusted (multiplies MediaPipe's visibility)
JOINT_WEIGHTS = {
    "face": 0.5, "shoulder": 1.0, "elbow": 1.0, "wrist": 1.0, "pinky": 0.35,
    "index": 0.35, "thumb": 0.35, "hip": 0.8, "knee": 0.35, "ankle": 0.45,
    "heel": 0.3, "foot_index": 0.35, "hand": 0.35,
}


def joint_weight_array(override=None):
    table = {**JOINT_WEIGHTS, **(override or {})}
    w = np.full(N_JOINT, table["hand"])
    for i, name in enumerate(POSE_NAMES):
        key = "face" if i <= 10 else name.split("_", 1)[1]
        w[i] = table.get(name, table[key])      # an exact joint name wins
    return w


def parse_hint(name):
    """(azimuth, elevation) in degrees guessed from words in a camera name"""
    words = set(re.split(r"[^a-z]+", (position_label(name) or "").lower()))
    fb = 0 if "front" in words else 180 if "back" in words else None
    side = 1 if "left" in words else -1 if "right" in words else 0
    az = None
    if side:
        az = side * (70.0 if fb is None else 40.0 if fb == 0 else 140.0)
    elif fb is not None:
        az = float(fb)
    el = 30.0 if words & {"high", "top"} else -20.0 if words & {"low", "bottom"} else None
    return az, el


@dataclass
class Config:
    focal_px: float | dict | None = None   # known focal length(s), fixed
    focal_prior: float = 0.8          # prior focal / long image side
    focal_prior_log_sigma: float = 0.20
    per_camera_focal: bool = False
    pixel_sigma: float = 8.0          # 2D landmark noise at a 1920 px long side
    calib_pixel_sigma: float = 8.0   # same, while solving for the cameras
    bone_sigma: float = 0.015         # m
    world_sigma_xy: float = 0.08      # m, MediaPipe 3D prior, image plane
    world_sigma_z: float = 0.20       # m, MediaPipe 3D prior, depth
    calib_frames: int = 200           # all timestamps of short clips
    max_offset_frames: float = 5.0    # clock offset search range (reference frames)
    max_gap_frames: int = 3           # longer landmark dropouts are not interpolated
    fps: float | None = None          # output timeline rate (default: reference camera's)
    camera_motion: str = "static"     # "moving" is reserved, not implemented
    diagnostics: bool = False         # noise analysis, debug arrays, part labels, face
    voxel: float = 0.006
    mask_dilate_px: int = 9
    min_view_frac: float = 0.99       # fraction of views that must agree
    max_points: int = 100000
    reject_px: float = 45.0           # a whole camera-frame is dropped above this
    silhouette_sigma: float = 4.0    # px, epipolar tangency noise (0 disables)
    silhouette_frames: int = 100
    starts: int = 16
    joint_weights: dict | None = None
    hint_sigma_deg: float = 45.0      # azimuth prior from camera names, 0 disables
    smooth_window: int = 5
    hand_smoothing: float = 1.0       # skeleton export: higher = steadier hands, less detail
    arm_shake_m: float = 0.015        # skeleton export: follow elbows/wrists where they leave the
                                      # smoothed path by more than this (large = plain smoothing)
    face_threshold: float = 3.0       # skeleton export: lip motion above this many noise
                                      # levels is left unsmoothed (large = always smooth)
    envelope: float = 1.6             # capsule radius factor bounding the hull
    windows: int = 6                  # for the camera noise analysis


# ---------------------------------------------------------------- input
def decode_mask(seg) -> np.ndarray:
    """COCO compressed RLE -> bool (H, W). Uses pycocotools when installed."""
    h, w = seg["size"]
    try:
        from pycocotools import mask as M
        return M.decode({"size": [h, w], "counts": seg["counts"].encode("ascii")}).astype(bool)
    except ImportError:
        s, p, cnts = seg["counts"], 0, []
        while p < len(s):
            x, k, more = 0, 0, True
            while more:
                c = ord(s[p]) - 48
                x |= (c & 0x1f) << (5 * k)
                more = bool(c & 0x20)
                p, k = p + 1, k + 1
                if not more and c & 0x10:
                    x |= -1 << (5 * k)
            if len(cnts) > 2:
                x += cnts[-2]
            cnts.append(x)
        flat = np.repeat(np.arange(len(cnts)) % 2, cnts).astype(bool)
        return flat.reshape((w, h)).T


def load_records(path) -> list[dict]:
    text = Path(path).read_text().strip()
    try:
        data = json.loads(text)
        recs = data if isinstance(data, list) else data.get("frames", [data])
    except json.JSONDecodeError:
        recs = [json.loads(line) for line in text.splitlines() if line.strip()]
    return sorted(recs, key=lambda r: r["timestamp_ms"])


def camera_name(path, metadata=None) -> str:
    if metadata and metadata.get("description"):
        return str(metadata["description"])
    stem = re.sub(r"^[0-9a-f]{8}-", "", Path(path).name).split(".")[0]
    return stem


POSITION_WORDS = {"front", "back", "left", "right", "high", "low", "top", "bottom"}


def position_label(name):
    """the underscore separated part of a name that says where the camera is:
    'alarm_scene254_right-high' -> 'right-high'. None if there is no such part."""
    found = []
    for part in reversed(name.split("_")):       # the last such part(s) win
        if POSITION_WORDS & set(re.split(r"[^a-z]+", part.lower())):
            found.insert(0, part)
        elif found:
            break
    return "_".join(found) or None


def camera_names(paths, metas):
    """short position labels when every file has a distinct one, else full names"""
    full = [camera_name(p, m) for p, m in zip(paths, metas)]
    short = [position_label(n) or n for n in full]
    return short if len({n.lower() for n in short}) == len(short) else full


def file_metadata(path):
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data.get("metadata", {}) if isinstance(data, dict) else {}


def image_size(meta, records, override=None):
    """(width, height) of one camera: metadata, else the mask's own size"""
    size = override or meta.get("size")
    if size:
        return size["width"], size["height"]
    h, w = next(r["segmentation_mask"] for r in records if r.get("segmentation_mask"))["size"]
    return w, h


def parse_track(records, W, H) -> tmp.Track:
    T = len(records)
    uv, conf = np.zeros((T, N_JOINT, 2)), np.zeros((T, N_JOINT))
    world = np.zeros((T, N_JOINT, 3))
    face, masks = [None] * T, [None] * T
    arr = lambda lms: np.array([[p["x"], p["y"], p["z"]] for p in lms])
    for i, r in enumerate(records):
        masks[i] = r.get("segmentation_mask") or None
        if r.get("face_landmarks"):
            face[i] = arr(r["face_landmarks"])[:, :2] * (W, H)
        if not r.get("pose_landmarks"):
            continue
        p = r["pose_landmarks"]
        uv[i, :33] = arr(p)[:, :2] * (W, H)
        world[i, :33] = arr(r["pose_world_landmarks"])
        conf[i, :33] = [q.get("visibility", 1) * q.get("presence", 1) for q in p]
        inside = np.all((uv[i, :33] >= 0) & (uv[i, :33] < (W, H)), axis=1)
        conf[i, :33] *= np.where(inside, 1.0, 0.1)
        for sl, key in ((LH, "left_hand"), (RH, "right_hand")):
            if r.get(key + "_landmarks"):
                uv[i, sl] = arr(r[key + "_landmarks"])[:, :2] * (W, H)
                world[i, sl] = arr(r[key + "_world_landmarks"])
                conf[i, sl] = 0.7
    return tmp.Track(np.array([r["timestamp_ms"] for r in records], float),
                     uv, conf, world, face, masks)


@dataclass
class Frame:
    timestamp_ms: float
    uv: np.ndarray       # (C, 75, 2) pixels
    conf: np.ndarray     # (C, 75) 0..1
    world: np.ndarray    # (C, 75, 3) MediaPipe hip-centred metres (camera axes)
    face: list           # per camera (478, 2) pixels or None
    masks: list          # per camera RLE dict or None
    index: list          # per camera record index or -1
    source_ms: list      # per camera record timestamp or None


def make_frames(tracks, offsets, ref, cfg):
    """Sample every camera on one uniform timeline (offset corrected). Short
    dropouts are interpolated; long ones are left empty; timestamps seen by fewer
    than two cameras are skipped. Returns (frames, skipped_timestamps)."""
    times = tmp.timeline(tracks[ref], cfg.fps)
    res = [tmp.resample(tr, times + off, cfg.max_gap_frames) for tr, off in zip(tracks, offsets)]
    frames, skipped = [], []
    for k, t in enumerate(times):
        idx = [int(r[3][k]) for r in res]
        if sum(r[1][k, :33].max() > 0 for r in res) < 2:
            skipped.append(float(t))
            continue
        frames.append(Frame(
            float(t), np.stack([r[0][k] for r in res]), np.stack([r[1][k] for r in res]),
            np.stack([r[2][k] for r in res]),
            [tr.face[i] if i >= 0 else None for tr, i in zip(tracks, idx)],
            [tr.masks[i] if i >= 0 else None for tr, i in zip(tracks, idx)], idx,
            [float(tr.ts[i]) if i >= 0 else None for tr, i in zip(tracks, idx)]))
    return frames, skipped


# ---------------------------------------------------------------- geometry
@dataclass
class Cameras:
    names: list
    W: np.ndarray    # (C,) pixels
    H: np.ndarray    # (C,)
    f: np.ndarray    # (C,)
    R: np.ndarray    # (C,3,3) world -> camera
    t: np.ndarray    # (C,3)
    std: dict = field(default_factory=dict)

    @property
    def long(self):
        return np.maximum(self.W, self.H)

    @property
    def centre(self):
        return np.stack([self.W, self.H], 1) / 2

    def px(self, c):
        """pixel thresholds are quoted for a 1920 px long side"""
        return self.long[c] / 1920

    def K(self, c):
        return np.array([[self.f[c], 0, self.W[c] / 2], [0, self.f[c], self.H[c] / 2], [0, 0, 1.]])

    def center(self, c):
        return -self.R[c].T @ self.t[c]

    def project(self, c, X):
        Xc = X @ self.R[c].T + self.t[c]
        z = np.maximum(Xc[..., 2], 0.05)
        return Xc[..., :2] / z[..., None] * self.f[c] + self.centre[c], Xc[..., 2]


def weighted_kabsch(A, B, w):
    """rotation R with (B - cb) ~= R (A - ca)"""
    w = w / w.sum()
    U, _, Vt = np.linalg.svd(((A - w @ A) * w[:, None]).T @ (B - w @ B))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return (U @ D @ Vt).T


def robust_rotation(A, B, w, iters=10):
    """IRLS Kabsch: joints whose 3D disagrees across views are down-weighted
    automatically (in practice the torso dominates when the limbs move)."""
    cur = w.copy()
    for _ in range(iters):
        R = weighted_kabsch(A, B, cur)
        r = np.linalg.norm((B - cur @ B / cur.sum()) - (A - cur @ A / cur.sum()) @ R.T, axis=1)
        cur = w / (1 + (r / 0.05) ** 2)
    return R


def solve_translation(Xrot, uv, w, f, centre):
    """linear solve of t in  uv = f (X + t)_xy / (X + t)_z + centre"""
    d = uv - centre
    sw = np.sqrt(w)
    A = np.zeros((len(uv), 2, 3))
    A[:, 0, 0] = A[:, 1, 1] = f
    A[:, :, 2] = -d
    b = d * Xrot[:, 2:3] - f * Xrot[:, :2]
    A, b = A * sw[:, None, None] / f, b * sw[:, None] / f
    return np.linalg.lstsq(A.reshape(-1, 3), b.ravel(), rcond=None)[0]


def bone_priors(frames):
    """median MediaPipe world bone length over cameras and frames"""
    out = {}
    for a, b in RIGID:
        vals = [np.linalg.norm(fr.world[c, a] - fr.world[c, b])
                for fr in frames for c in range(len(fr.uv))
                if min(fr.conf[c, a], fr.conf[c, b]) > 0.6]
        if vals:
            out[(a, b)] = float(np.median(vals))
    return out


# ---------------------------------------------------------------- silhouette constraint
def outline(seg):
    """convex hull (N,3 homogeneous) of the largest mask blob, plus a flag per
    point that is False where the silhouette is cut off by the image border"""
    m = decode_mask(seg).astype(np.uint8)
    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None
    h = cv2.convexHull(max(cnts, key=cv2.contourArea))[:, 0].astype(float)
    H, W = m.shape
    inner = (h[:, 0] > 2) & (h[:, 0] < W - 3) & (h[:, 1] > 2) & (h[:, 1] < H - 3)
    return np.c_[h, np.ones(len(h))], inner


def stack_outlines(outlines):
    """list (frames) of list (cameras) of outline() -> padded arrays"""
    F, C = len(outlines), len(outlines[0])
    M = max([len(o[0]) for views in outlines for o in views if o is not None] or [1])
    H = np.zeros((F, C, M, 3))
    inner, valid = np.zeros((F, C, M), bool), np.zeros((F, C, M), bool)
    for k, views in enumerate(outlines):
        for c, o in enumerate(views):
            if o is not None:
                n = len(o[0])
                H[k, c] = o[0][0]                    # padding repeats a real point
                H[k, c, :n] = o[0]
                inner[k, c, :n], valid[k, c, :n] = o[1], True
                inner[k, c, n:] = o[1][0]
    return H, inner, valid


def tangency_residuals(R, t, f, centre, stacked):
    """For every ordered camera pair: the two epipolar planes tangent to the
    silhouette in view i must also be tangent to the silhouette in view j.
    Independent of landmarks. Returns signed pixel distances (fixed length)."""
    H, inner, valid = stacked
    F, C = H.shape[:2]
    present = valid.any(2)
    count = np.maximum(valid.sum(2), 1)
    Ki = [np.array([[f[c], 0, centre[c, 0]], [0, f[c], centre[c, 1]], [0, 0, 1.]]) for c in range(C)]
    Kinv = [np.linalg.inv(k) for k in Ki]
    rows = np.arange(F)
    out = []
    for i in range(C):
        for j in range(C):
            if i == j:
                continue
            Rij = R[j] @ R[i].T
            tij = t[j] - Rij @ t[i]
            tx = np.array([[0, -tij[2], tij[1]], [tij[2], 0, -tij[0]], [-tij[1], tij[0], 0]])
            Fm = Kinv[j].T @ tx @ Rij @ Kinv[i]
            e = Ki[i] @ (R[i] @ (-R[j].T @ t[j]) + t[i])        # epipole of j in i
            d = H[:, i, :, :2] * e[2] - e[:2]
            ref = (d * valid[:, i, :, None]).sum(1) / count[:, i, None]
            ang = np.arctan2(ref[:, None, 0] * d[..., 1] - ref[:, None, 1] * d[..., 0],
                             (d * ref[:, None]).sum(2))
            lo, hi = ang.argmin(1), ang.argmax(1)
            usable = (present[:, i] & present[:, j]
                      & (ang[rows, hi] - ang[rows, lo] < 0.9 * np.pi))  # epipole outside silhouette
            r = np.zeros((F, 2))
            for k, idx in enumerate((lo, hi)):
                line = H[rows, i, idx] @ Fm.T
                dist = (H[:, j] @ line[..., None])[..., 0] / np.maximum(
                    np.hypot(line[:, 0], line[:, 1]), 1e-12)[:, None]
                a, b = dist.argmin(1), dist.argmax(1)
                a = np.where(np.abs(dist[rows, a]) < np.abs(dist[rows, b]), a, b)
                ok = usable & inner[rows, i, idx] & inner[rows, j, a]
                r[:, k] = np.where(ok, dist[rows, a], 0)
            out.append(r)
    return np.stack(out, 1).ravel()


_START = time.time()


def log(msg):
    print(f"  [{time.time() - _START:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- bundle adjustment
def _cross_matrix(v):
    """(n,3) -> (n,3,3) with M @ x = v x x"""
    M = np.zeros((len(v), 3, 3))
    M[:, 0, 1], M[:, 0, 2], M[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    return M - M.transpose(0, 2, 1)


def _robust(e2):
    """Cauchy-like loss of squared normalised residuals and its weight"""
    return 4 * np.log1p(e2 / 4), 1 / (1 + e2 / 4)


class Bundle:
    """Jointly refines cameras and 3D joints. With fixed cameras it triangulates.

    Levenberg-Marquardt with analytic derivatives. Joints of different
    timestamps do not interact, so they are eliminated frame by frame (Schur
    complement) and only a small system for the cameras is left: cost grows
    linearly with the number of timestamps.

    Gauge: camera 0 has R = I while solving. Every frame's joints are hip
    centred near the origin; camera translations absorb the static rig."""

    def __init__(self, cams: Cameras, frames, X0, bones, cfg: Config, fix_cams=False,
                 outlines=None, hints=None, per_focal=None, fix_focal=False):
        self.cams, self.frames, self.cfg = cams, frames, cfg
        C, F = len(cams.names), len(frames)
        self.C, self.F, self.fix = C, F, fix_cams
        self.stacked = None
        if outlines and cfg.silhouette_sigma and not fix_cams:
            self.stacked = stack_outlines(outlines)
            # keeps the silhouette : landmark balance independent of frame counts
            self.sil_weight = np.sqrt(2 * F / len(outlines))
        self.hints = [] if fix_cams or not cfg.hint_sigma_deg else \
            [(c, np.radians(a)) for c, a in enumerate(hints or []) if c and a is not None]
        jw = joint_weight_array(cfg.joint_weights)
        rel = getattr(cams, "reliability", None)
        self.weight = np.broadcast_to(jw, (C, N_JOINT)) * (1 if rel is None else rel)

        uv = np.stack([fr.uv for fr in frames])             # F,C,J,2
        conf = np.stack([fr.conf for fr in frames])
        world = np.stack([fr.world for fr in frames])
        self.used = (conf > 0.05).any(1)                    # F,J
        self.used[:, :N_POSE] = True
        self.fi, self.c, self.j = np.nonzero((conf > 0.05) & self.used[:, None])
        self.uv = uv[self.fi, self.c, self.j]
        self.w = conf[self.fi, self.c, self.j] * self.weight[self.c, self.j]
        pose = self.j < N_POSE
        self.pf, self.pc, self.pj = self.fi[pose], self.c[pose], self.j[pose]
        self.world = world[self.pf, self.pc, self.pj]
        self.pw = np.sqrt(conf[self.pf, self.pc, self.pj] * self.weight[self.pc, self.pj] / 2)
        bl = list(bones.items())
        self.ba = np.array([a for (a, b), _ in bl], int)
        self.bb = np.array([b for (a, b), _ in bl], int)
        self.bl = np.array([v for _, v in bl], float)

        per = cfg.per_camera_focal if per_focal is None else per_focal
        # focal parameters are relative to each image's long side, so one shared
        # value still makes sense across resolutions
        self.nf = 0 if fix_cams or cfg.focal_px or fix_focal else (C if per else 1)
        self.nc = 0 if fix_cams else 3 + 6 * (C - 1) + self.nf
        R = np.array(cams.R, float)
        t = np.array(cams.t, float)
        logf = np.log(cams.f / cams.long)
        if self.nf == 1:
            logf = np.full(C, logf.mean())
        self.x0 = (R, t, logf, np.array(X0, float))

    # state = (R, t, log relative focal, points)
    def _step(self, x, dc, dp):
        R, t, logf, P = x
        R, t, logf = R.copy(), t.copy(), logf.copy()
        if not self.fix:
            t[0] += dc[:3]
            for c in range(1, self.C):
                q = dc[3 + 6 * (c - 1):3 + 6 * c]
                R[c] = Rotation.from_rotvec(q[:3]).as_matrix() @ R[c]
                t[c] += q[3:]
            if self.nf:
                logf += dc[self.nc - self.nf:]
        return R, t, logf, P + dp

    def _camera_terms(self, R, t, logf):
        """residuals that depend on the cameras only: silhouettes and name hints"""
        res = []
        if self.stacked is not None:
            cm = self.cams
            px = np.median(cm.long) / 1920
            e = tangency_residuals(R, t, np.exp(logf) * cm.long, cm.centre, self.stacked)
            e = e / (self.cfg.silhouette_sigma * px)
            res.append(np.sign(e) * np.sqrt(_robust(e ** 2)[0]) * self.sil_weight)
        for c, az in self.hints:       # soft azimuth prior relative to camera 0
            to0, toc = -t[0], -R[c].T @ t[c]
            got = np.arctan2(toc[0], -toc[2]) - np.arctan2(to0[0], -to0[2])
            d = np.angle(np.exp(1j * (got - az)))
            res.append(np.array([d / np.radians(self.cfg.hint_sigma_deg) * np.sqrt(self.F)]))
        return np.concatenate(res) if res else np.zeros(0)

    def _evaluate(self, x, derivatives):
        cfg, cm, F, C, nc = self.cfg, self.cams, self.F, self.C, self.nc
        R, t, logf, P = x
        f = np.exp(logf) * cm.long
        fi, c, j = self.fi, self.c, self.j
        n = len(fi)

        # reprojection
        RX = np.einsum("nij,nj->ni", R[c], P[fi, j])
        Xc = RX + t[c]
        z = np.maximum(Xc[:, 2], 0.05)
        ray = Xc[:, :2] / z[:, None]
        noise = cfg.calib_pixel_sigma if not self.fix else cfg.pixel_sigma
        scale = np.sqrt(self.w) / (noise * cm.long[c] / 1920)
        e = (ray * f[c, None] + cm.centre[c] - self.uv) * scale[:, None]
        rho, wr = _robust((e ** 2).sum(1))
        cost = rho.sum()

        # MediaPipe 3D (hip centred, camera axes) as a weak anisotropic prior
        pf, pc, pj = self.pf, self.pc, self.pj
        hip = 0.5 * (P[pf, 23] + P[pf, 24])
        rel = np.einsum("nij,nj->ni", R[pc], P[pf, pj] - hip)
        D = self.pw[:, None] / np.array([cfg.world_sigma_xy, cfg.world_sigma_xy, cfg.world_sigma_z])
        ep = (rel - self.world) * D
        cost += (ep ** 2).sum()

        d = P[:, self.ba] - P[:, self.bb]                      # bone lengths
        length = np.linalg.norm(d, axis=2)
        eb = (length - self.bl) / cfg.bone_sigma
        eh = (P[:, 23] + P[:, 24]) / 2 / 0.3                   # translation gauge
        cost += (eb ** 2).sum() + (eh ** 2).sum()
        if self.nf:
            ef = (logf[:self.nf] - np.log(cfg.focal_prior)) / cfg.focal_prior_log_sigma * np.sqrt(F)
            cost += (ef ** 2).sum()
        es = self._camera_terms(R, t, logf) if not self.fix else np.zeros(0)
        cost = 0.5 * (cost + (es ** 2).sum())
        n_res = 2 * n + 3 * len(pf) + eb.size + eh.size + self.nf + len(es)
        if not derivatives:
            return cost, n_res

        J3 = 3 * N_JOINT
        Hpp = np.zeros((F, N_JOINT, N_JOINT, 3, 3))
        gp = np.zeros((F, N_JOINT, 3))
        Hpc = np.zeros((F, N_JOINT, 3, nc))
        Hcc, gc = np.zeros((nc, nc)), np.zeros(nc)

        def camera_columns(cam, J_rot, J_t, J_logf):
            """(m, rows, nc) Jacobian from per observation camera blocks"""
            J = np.zeros((len(cam), J_rot.shape[1], nc))
            for k in range(C):
                m = cam == k
                if k == 0:
                    if J_t is not None:
                        J[m, :, 0:3] = J_t[m]
                else:
                    base = 3 + 6 * (k - 1)
                    J[m, :, base:base + 3] = J_rot[m]
                    if J_t is not None:
                        J[m, :, base + 3:base + 6] = J_t[m]
                if self.nf and J_logf is not None:
                    J[m, :, nc - self.nf + (k if self.nf == C else 0)] = J_logf[m]
            return J

        def add(frame, slots, blocks, res, Jc):
            """accumulate normal equations of residual rows that touch the joints
            `slots` (list of index arrays) through `blocks` (m, rows, 3)"""
            for a, (ja, Ja) in enumerate(zip(slots, blocks)):
                np.add.at(gp, (frame, ja), np.einsum("nri,nr->ni", Ja, res))
                for jb, Jb in zip(slots, blocks):
                    np.add.at(Hpp, (frame, ja, jb), np.einsum("nri,nrk->nik", Ja, Jb))
                if Jc is not None:
                    np.add.at(Hpc, (frame, ja), np.einsum("nri,nrm->nim", Ja, Jc))
            if Jc is not None:
                nonlocal Hcc, gc
                Hcc += np.einsum("nri,nrk->ik", Jc, Jc, optimize=True)
                gc += np.einsum("nri,nr->i", Jc, res)

        A = np.zeros((n, 2, 3))                     # d pixel / d camera point
        A[:, 0, 0] = A[:, 1, 1] = f[c] / z
        A[:, :, 2] = -ray * (f[c] / z)[:, None] * (Xc[:, 2] > 0.05)[:, None]
        s = (scale * np.sqrt(wr))[:, None, None]
        A = A * s
        Jp = np.einsum("nij,njk->nik", A, R[c])
        Jc = None
        if nc:
            Jc = camera_columns(c, -A @ _cross_matrix(RX), A, ray * f[c, None] * s[:, :, 0])
        add(fi, [j], [Jp], e * np.sqrt(wr)[:, None], Jc)

        DR = D[:, :, None] * R[pc]
        Jc = None
        if nc:
            Jc = camera_columns(pc, -D[:, :, None] * _cross_matrix(rel), None, None)
        h23, h24 = np.full(len(pf), 23), np.full(len(pf), 24)
        add(pf, [pj, h23, h24], [DR, -0.5 * DR, -0.5 * DR], ep, Jc)

        fb = np.repeat(np.arange(F), len(self.bl))
        u = (d / np.maximum(length, 1e-9)[..., None]).reshape(-1, 1, 3) / cfg.bone_sigma
        add(fb, [np.tile(self.ba, F), np.tile(self.bb, F)], [u, -u], eb.reshape(-1, 1), None)
        fr = np.arange(F)
        I = np.broadcast_to(np.eye(3) * (0.5 / 0.3), (F, 3, 3))
        add(fr, [np.full(F, 23), np.full(F, 24)], [I, I], eh, None)

        if self.nf:
            k = np.arange(nc - self.nf, nc)
            w = np.sqrt(F) / cfg.focal_prior_log_sigma
            Hcc[k, k] += w ** 2
            gc[k] += w * ef
        if len(es):                                  # numeric, cameras only
            J = np.zeros((len(es), nc))
            zero = np.zeros_like(P)
            for k in range(nc):
                dc = np.zeros(nc)
                dc[k] = 1e-6
                R2, t2, l2, _ = self._step((R, t, logf, zero), dc, zero)
                J[:, k] = (self._camera_terms(R2, t2, l2) - es) / 1e-6
            Hcc += J.T @ J
            gc += J.T @ es

        Hpp = Hpp.transpose(0, 1, 3, 2, 4).reshape(F, J3, J3)
        return cost, n_res, Hpp, gp.reshape(F, J3), Hpc.reshape(F, J3, nc), Hcc, gc

    def solve(self, max_iter=60, ftol=1e-5):
        x, lam, nu = self.x0, 1e-3, 2.0
        J3, nc = 3 * N_JOINT, self.nc
        unused = np.repeat(~self.used, 3, axis=1)           # F, 3J
        diag = np.arange(J3)
        cost, n_res, Hpp, gp, Hpc, Hcc, gc = self._evaluate(x, True)
        it = 0
        while it < max_iter:
            it += 1
            A = Hpp.copy()
            A[:, diag, diag] += lam * np.maximum(Hpp[:, diag, diag], 1e-3) + unused
            sol = np.linalg.solve(A, np.concatenate([Hpc, gp[..., None]], 2))
            Y, y = sol[..., :nc], sol[..., nc]
            dc = np.zeros(nc)
            if nc:
                S = Hcc + lam * np.diag(np.maximum(np.diag(Hcc), 1e-3)) \
                    - np.einsum("fpi,fpk->ik", Hpc, Y, optimize=True)
                dc = -np.linalg.solve(S, gc - np.einsum("fpi,fp->i", Hpc, y))
            dp = -(y + Y @ dc)
            trial = self._step(x, dc, dp.reshape(self.F, N_JOINT, 3))
            new_cost = self._evaluate(trial, False)[0]
            # Nielsen's damping update, from how well the model predicted the drop
            gd = float(gc @ dc + (gp * dp).sum())
            dd = float((np.maximum(np.diag(Hcc), 1e-3) * dc ** 2).sum()
                       + (np.maximum(Hpp[:, diag, diag], 1e-3) * dp ** 2).sum())
            predicted = 0.5 * (lam * dd - gd)
            if new_cost < cost:
                gain = (cost - new_cost) / max(cost, 1e-12)
                ratio = (cost - new_cost) / max(predicted, 1e-12)
                x = trial
                lam = max(lam * max(1 / 3, 1 - (2 * min(ratio, 1) - 1) ** 3), 1e-7)
                nu = 2.0
                cost, n_res, Hpp, gp, Hpc, Hcc, gc = self._evaluate(x, True)
                if gain < ftol:
                    break
            else:
                lam, nu = lam * nu, nu * 2
                if lam > 1e7:
                    break
        R, t, logf, P = x
        X = np.where(self.used[..., None], P, np.nan)
        info = SimpleNamespace(cost=float(cost), iterations=it)
        if nc:
            A = Hpp.copy()
            A[:, diag, diag] += 1e-9 + unused
            info.reduced = Hcc - np.einsum("fpi,fpk->ik", Hpc, np.linalg.solve(A, Hpc), optimize=True)
            info.dof = max(1, n_res - nc - int(self.used.sum()) * 3)
        return info, R, t, np.exp(logf) * self.cams.long, X


def camera_uncertainty(sol, ba):
    """1-sigma from the Gauss-Newton covariance. Optimistic: model bias
    (distortion, landmark bias, sync) is not included."""
    s2 = max(2 * sol.cost / sol.dof, 1.0)
    sd = np.sqrt(np.clip(np.diag(np.linalg.pinv(sol.reduced)) * s2, 0, None))
    out = {"position_m": [float(np.linalg.norm(sd[:3]))], "rotation_deg": [0.0]}
    for c in range(1, ba.C):
        p = sd[3 + 6 * (c - 1):3 + 6 * c]
        out["rotation_deg"].append(float(np.degrees(np.linalg.norm(p[:3]))))
        out["position_m"].append(float(np.linalg.norm(p[3:])))
    if ba.nf:
        out["focal_rel"] = [float(v) for v in sd[ba.nc - ba.nf:ba.nc]]
    return out


def initial_guess(frames, names, W, H, f):
    """W, H, f are per camera arrays"""
    C, F = len(names), len(frames)
    R = [np.eye(3)]
    for c in range(1, C):
        A = np.concatenate([fr.world[0, :33] for fr in frames])
        B = np.concatenate([fr.world[c, :33] for fr in frames])
        w = np.concatenate([fr.conf[0, :33] * fr.conf[c, :33] for fr in frames])
        if (w > 0.1).sum() < 4:
            raise ValueError(f"{names[c]} shares too few visible joints with {names[0]}")
        R.append(robust_rotation(A, B, w + 1e-9))
    X0 = np.zeros((F, N_JOINT, 3))
    for k, fr in enumerate(frames):
        num, den = np.zeros((N_JOINT, 3)), np.zeros(N_JOINT)
        for c in range(C):
            w = fr.conf[c] ** 2
            num += w[:, None] * (fr.world[c] @ R[c])   # R_c^T applied to rows
            den += w
        X0[k] = num / np.maximum(den, 1e-9)[:, None]
    t = []
    for c in range(C):
        Xr = np.concatenate([X0[k, :33] @ R[c].T for k in range(F)])
        uv = np.concatenate([fr.uv[c, :33] for fr in frames])
        w = np.concatenate([fr.conf[c, :33] for fr in frames])
        t.append(solve_translation(Xr, uv, w, f[c], np.array([W[c], H[c]]) / 2))
    return Cameras(names, W, H, np.array(f, float), np.array(R), np.array(t)), X0


def select_frames(frames, n):
    """spread over the clip, taking the best detected frame of each chunk"""
    score = [fr.conf[:, :33].mean() for fr in frames]
    return [frames[max(ch, key=lambda i: score[i])]
            for ch in np.array_split(np.arange(len(frames)), min(n, len(frames)))]


def make_outlines(frames, n):
    step = max(1, len(frames) // max(n, 1))
    return [[outline(m) if m else None for m in fr.masks] for fr in frames[::step][:n]]


def apply_swaps(frames, c):
    for fr in frames:
        for pairs in tmp.LR_GROUPS.values():
            tmp.swap_group([fr.uv[c], fr.conf[c], fr.world[c]], pairs)


def known_focal(cfg, names):
    """per camera fixed focal in px, or None"""
    if not cfg.focal_px:
        return None
    if isinstance(cfg.focal_px, dict):
        missing = [n for n in names if n not in cfg.focal_px]
        if missing:
            raise ValueError(f"--focal-px given per camera but missing for {missing}")
        return np.array([cfg.focal_px[n] for n in names], float)
    return np.full(len(names), float(cfg.focal_px))


def multi_start(sel, names, W, H, bones, cfg, hints, seed=0, starts=None):
    outlines = make_outlines(sel, 4) if cfg.silhouette_sigma else []
    fixed = known_focal(cfg, names)
    rng = np.random.default_rng(seed)
    sols = []
    for trial in range(starts or cfg.starts):
        log(f"initial camera search {trial + 1}/{starts or cfg.starts}")
        f = fixed if fixed is not None else \
            cfg.focal_prior * (1.0, 0.8, 1.3)[trial % 3] * np.maximum(W, H)
        cams, X0 = initial_guess(sel, names, W, H, f)
        if trial >= 2:
            for c in range(1, len(names)):
                jitter = Rotation.from_rotvec(rng.normal(0, 0.35, 3)).as_matrix()
                cams.R[c] = jitter @ cams.R[c]
                if trial % 2 and hints[c][0] is not None:       # start from the name hint
                    az, el = np.radians(hints[c][0]), np.radians(hints[c][1] or 0.0)
                    pos = np.array([np.sin(az) * np.cos(el), -np.sin(el), -np.cos(az) * np.cos(el)])
                    z = -pos
                    x = np.cross([0, 1, 0], z)
                    x /= np.linalg.norm(x)
                    cams.R[c] = np.stack([x, np.cross(z, x), z])
            for c in range(len(names)):
                Xr = np.concatenate([X0[k, :33] @ cams.R[c].T for k in range(len(sel))])
                cams.t[c] = solve_translation(
                    Xr, np.concatenate([fr.uv[c, :33] for fr in sel]),
                    np.concatenate([fr.conf[c, :33] for fr in sel]), f[c], cams.centre[c])
        ba = Bundle(cams, sel, X0, bones, cfg, outlines=outlines,
                    hints=[h[0] for h in hints], per_focal=False)
        out = ba.solve(100, 1e-4)
        sols.append((out[0].cost, trial, out, ba, cams))
    sols.sort(key=lambda q: q[:2])
    return sols


def camera_error(solution, frames, c):
    """median reprojection error (px at 1920 long side) under a multi-start solution"""
    _, _, (_, R, t, f, X), ba, _ = solution
    cm = Cameras(ba.cams.names, ba.cams.W, ba.cams.H, np.array(f, float), R, t)
    err = [np.linalg.norm(cm.project(c, X[k, :33])[0] - fr.uv[c, :33], axis=1)[fr.conf[c, :33] > 0.5]
           for k, fr in enumerate(frames)]
    return float(np.median(np.concatenate(err)) / cm.px(c))


def calibrate(frames, names, W, H, cfg: Config, hints=None):
    """Static cameras solved jointly over frames spread across the whole clip:
    1 multi-start on a few frames, 2 test whole-camera left/right flips,
    3 more frames with learned per camera/joint reliability."""
    hints = hints or [(None, None)] * len(names)
    sel = select_frames(frames, cfg.calib_frames)
    few = select_frames(sel, 12)
    bones = bone_priors(sel)
    sols = multi_start(few, names, W, H, bones, cfg, hints)
    flipped = []
    for c in range(1, len(names)):
        cost0 = sols[0][0]
        if camera_error(sols[0], few, c) < 30:
            continue                     # already fits: a flip cannot be hiding
        apply_swaps(sel, c)              # `few` shares these Frame objects
        trial = multi_start(few, names, W, H, bones, cfg, hints, starts=4)
        if trial[0][0] < 0.8 * cost0:
            sols, flipped = trial, flipped + [names[c]]
        else:
            apply_swaps(sel, c)
    cost, _, (_, R, t, f, _), ba, cams = sols[0]
    close = [q for q in sols[1:] if q[0] < 1.01 * cost]
    spread = max([np.degrees(Rotation.from_matrix(q[2][1][c] @ R[c].T).magnitude())
                  for q in close for c in range(1, len(names))] or [0.0])
    stability = {"starts": len(sols), "within_1pct_of_best": len(close) + 1,
                 "max_rotation_spread_deg": float(spread)}

    cams.R, cams.t, cams.f = R, t, np.array(f, float)
    hint_az = [h[0] for h in hints]
    outlines = make_outlines(sel, cfg.silhouette_frames) if cfg.silhouette_sigma else []

    def refine():
        X0 = np.zeros((len(sel), N_JOINT, 3))
        for k, fr in enumerate(sel):                  # 3D start in the current rig
            num = sum((fr.conf[c] ** 2)[:, None] * (fr.world[c] @ cams.R[c]) for c in range(len(names)))
            X0[k] = num / np.maximum((fr.conf ** 2).sum(0), 1e-9)[:, None]
        b = Bundle(cams, sel, X0, bones, cfg, outlines=outlines, hints=hint_az)
        sol, R, t, f, X = b.solve(60)
        cams.R, cams.t, cams.f = R, t, np.array(f, float)
        return sol, b, X

    log(f"joint solve over {len(sel)} timestamps (pass 1 of 2)")
    sol, ba, X = refine()
    # learn which landmarks each camera gets wrong, then solve again
    res = np.full((len(sel), len(names), N_JOINT), np.nan)
    for c in range(len(names)):
        uvp, _ = cams.project(c, np.nan_to_num(X))
        for k, fr in enumerate(sel):
            ok = (fr.conf[c] > 0.3) & np.isfinite(X[k, :, 0])
            res[k, c, ok] = np.linalg.norm(uvp[k] - fr.uv[c], axis=1)[ok] / cams.px(c)
    med = np.nanmedian(res, axis=0)
    cams.reliability = np.where(np.isfinite(med), np.clip(1 / (1 + (med / 25) ** 2), 0.1, 1), 1)
    log("joint solve, pass 2 of 2 (with per camera landmark reliability)")
    sol, ba, X = refine()
    cams.std = camera_uncertainty(sol, ba)
    cams.std["multi_start"] = stability
    cams.std["whole_camera_left_right_flips"] = flipped
    cams.std["calibration_frames"] = len(sel)
    if outlines:
        e = tangency_residuals(cams.R, cams.t, cams.f, cams.centre, stack_outlines(outlines))
        cams.std["silhouette_tangency_px_median"] = float(np.median(np.abs(e[e != 0])))
    return cams, bones


def window_analysis(frames, cams, bones, cfg):
    """Re-estimate the camera poses (landmarks + silhouettes only, focal fixed)
    from independent time windows. Real cameras do not move, so the spread is
    estimation noise. Returns per window relative poses and their average."""
    n = min(cfg.windows, len(frames) // 4)
    if n < 2:
        return None
    rel = []
    for chunk in np.array_split(np.arange(len(frames)), n):
        sel = select_frames([frames[i] for i in chunk], 5)
        cm = Cameras(cams.names, cams.W, cams.H, cams.f.copy(), cams.R.copy(), cams.t.copy())
        cm.reliability = getattr(cams, "reliability", None)
        X0 = np.zeros((len(sel), N_JOINT, 3))
        for k, fr in enumerate(sel):
            num = sum((fr.conf[c] ** 2)[:, None] * (fr.world[c] @ cm.R[c]) for c in range(len(cm.names)))
            X0[k] = num / np.maximum((fr.conf ** 2).sum(0), 1e-9)[:, None]
        ref_R, ref_t = cm.R[0].copy(), cm.t[0].copy()
        # the solver's gauge is camera 0 = identity
        cm.t = np.array([cm.t[c] for c in range(len(cm.names))])
        X0 = X0 @ ref_R.T
        cm.R = np.array([R @ ref_R.T for R in cm.R])
        ba = Bundle(cm, sel, X0, bones, cfg, outlines=make_outlines(sel, 3), fix_focal=True)
        _, R, t, _, _ = ba.solve(40)
        rel.append([(R[c] @ R[0].T, t[c] - R[c] @ R[0].T @ t[0]) for c in range(len(cm.names))])
    return rel


def summarise_windows(rel, cams):
    """compare window estimates with the clip-wide joint solution"""
    out = {"n_windows": len(rel), "cameras": {}}
    for c in range(1, len(cams.names)):
        Rs = Rotation.from_matrix(np.array([w[c][0] for w in rel]))
        centres = np.array([-w[c][0].T @ w[c][1] for w in rel])   # in ref camera axes
        mean_R = Rs.mean()
        joint_R = cams.R[c] @ cams.R[0].T
        joint_C = cams.R[0] @ (cams.center(c) - cams.center(0))
        out["cameras"][cams.names[c]] = {
            "rotation_std_deg": float(np.degrees(np.sqrt(np.mean((Rs * mean_R.inv()).magnitude() ** 2)))),
            "position_std_m": float(np.linalg.norm(centres.std(0))),
            "mean_rotation_vs_joint_deg": float(np.degrees(
                (mean_R * Rotation.from_matrix(joint_R).inv()).magnitude())),
            "mean_position_vs_joint_m": float(np.linalg.norm(centres.mean(0) - joint_C)),
            "per_window_rotation_from_mean_deg": np.degrees((Rs * mean_R.inv()).magnitude()).tolist()}
    return out


def averaged_cameras(rel, cams):
    """cameras replaced by the average of the window estimates"""
    for c in range(1, len(cams.names)):
        R = Rotation.from_matrix(np.array([w[c][0] for w in rel])).mean().as_matrix()
        centre = np.mean([-w[c][0].T @ w[c][1] for w in rel], axis=0)
        C = cams.center(0) + cams.R[0].T @ centre
        cams.R[c] = R @ cams.R[0]
        cams.t[c] = -cams.R[c] @ C


def triangulate_frame(cams, fr: Frame, bones, cfg):
    """joints for one frame with fixed cameras; drops glitched camera frames and
    repairs left/right label flips."""
    conf, uv, world = fr.conf.copy(), fr.uv.copy(), fr.world.copy()
    flags = {}

    def run():
        f2 = Frame(fr.timestamp_ms, uv, conf, world, fr.face, fr.masks, fr.index, fr.source_ms)
        X0 = np.zeros((1, N_JOINT, 3))
        num, den = np.zeros((N_JOINT, 3)), np.zeros(N_JOINT)
        for c in range(len(cams.names)):
            w = conf[c] ** 2
            num += w[:, None] * (world[c] @ cams.R[c])
            den += w
        X0[0] = num / np.maximum(den, 1e-9)[:, None]
        X = Bundle(cams, [f2], X0, bones, cfg, fix_cams=True).solve(20)[4][0]
        err = np.full((len(cams.names), N_JOINT), np.nan)
        for c in range(len(cams.names)):
            p, _ = cams.project(c, np.nan_to_num(X))
            ok = (conf[c] > 0.5) & np.isfinite(X[:, 0])
            err[c, ok] = np.linalg.norm(p - uv[c], axis=1)[ok]
        return X, err

    X, err = run()
    # limb groups whose labels disagree with the other views get swapped back
    changed = False
    for c in range(len(cams.names)):
        p, _ = cams.project(c, np.nan_to_num(X))
        for group, pairs in tmp.LR_GROUPS.items():
            l, r = np.array(pairs).T
            idx, other = np.r_[l, r], np.r_[r, l]
            ok = (conf[c, idx] > 0.3) & (conf[c, other] > 0.3) & np.isfinite(X[idx, 0])
            if ok.sum() < 2:
                continue
            keep = np.median(np.linalg.norm(p[idx] - uv[c, idx], axis=1)[ok])
            swap = np.median(np.linalg.norm(p[idx] - uv[c, other], axis=1)[ok])
            if keep > 30 * cams.px(c) and swap < 0.5 * keep:
                tmp.swap_group([uv[c], conf[c], world[c]], pairs)
                flags[f"{cams.names[c]}:{group}"] = "left_right_swap_repaired"
                changed = True
    if changed:
        X, err = run()
    for _ in range(len(cams.names) - 2):
        med = [np.nanmedian(e[:33]) / cams.px(c) if np.isfinite(e[:33]).any() else 0
               for c, e in enumerate(err)]
        worst = int(np.argmax(med))
        if med[worst] <= cfg.reject_px:
            break
        p, _ = cams.project(worst, np.nan_to_num(X))
        conf[worst] = 0
        flags[cams.names[worst]] = f"rejected (median error {med[worst]:.0f}px)"
        X, err = run()
    views = (conf > 0.3).sum(0)
    # hands have no 3D prior, so a hand seen by a single camera has no depth
    X[N_POSE:][views[N_POSE:] < 2] = np.nan
    return X, err, views, flags


def triangulate_dlt(cams, uvs, valid):
    """uvs (C,N,2). Returns (N,3) and per-point reprojection RMS."""
    C, N = uvs.shape[:2]
    A = np.zeros((N, 2 * C, 4))
    for c in range(C):
        P = cams.K(c) @ np.c_[cams.R[c], cams.t[c]]
        for k in range(2):
            A[:, 2 * c + k] = (uvs[c, :, k, None] * P[2] - P[k]) / cams.f[c] * valid[c]
    Xh = np.linalg.svd(A)[2][:, -1]
    X = Xh[:, :3] / Xh[:, 3:]
    err = np.stack([np.linalg.norm(cams.project(c, X)[0] - uvs[c], axis=1) for c in range(C)])
    used = [c for c in range(C) if valid[c]]
    return X, np.sqrt((err[used] ** 2).mean(0))


# ---------------------------------------------------------------- world frame + scale
UP_TRUST = {"feet": 1.0, "shins": 0.6, "torso": 0.4, "camera": 0.3}


def up_cues(cams, Xs, vis, ref):
    """every available gravity cue: {name: (unit vector, reliability 0..1,
    usable on its own)}. Reliability = trust in the cue x landmark visibility
    x how well the geometry fits the assumption."""
    med = np.nanmedian(Xs, axis=0)
    unit = lambda v: v / np.linalg.norm(v)
    mid = lambda *i: med[list(i)].mean(0)
    seen = lambda idx: float(np.clip(np.mean(vis[idx]), 0, 1))
    known = lambda idx: np.isfinite(med[idx]).all()
    cues, torso = {}, None
    body = [11, 12, 23, 24]
    if known(body):
        torso = unit(mid(11, 12) - mid(23, 24))
        cues["torso"] = (torso, UP_TRUST["torso"] * seen(body), True)
    feet, shins = [29, 30, 31, 32], [25, 26, 27, 28]
    if torso is not None and known(feet):
        _, sv, Vt = np.linalg.svd(med[feet] - med[feet].mean(0))
        normal = Vt[2] * np.sign(Vt[2] @ torso)
        flat = sv[2] / max(sv[1], 1e-9)
        ok = sv[1] > 0.08 and flat < 0.15 and normal @ torso > 0.6
        if sv[1] > 0.04 and normal @ torso > 0.6:
            shape = np.clip(1 - flat / 0.3, 0, 1) * np.clip(sv[1] / 0.15, 0, 1)
            cues["feet"] = (normal, float(UP_TRUST["feet"] * seen(feet) * shape), bool(ok))
    if torso is not None and known(shins):
        legs = [unit(med[25] - med[27]), unit(med[26] - med[28])]
        v = unit(legs[0] + legs[1])
        if v @ torso > 0.7:
            parallel = np.clip((legs[0] @ legs[1] - 0.85) / 0.15, 0, 1)
            cues["shins"] = (v, float(UP_TRUST["shins"] * seen(shins) * parallel), True)
    cues["camera"] = (unit(-cams.R[ref][1]), UP_TRUST["camera"], True)
    return cues


def estimate_up(cams, Xs, vis, ref, mode):
    """gravity direction in solver coordinates, with the cue that produced it
    and a per cue report.
    auto: first usable of feet plane -> shins -> torso.
    combined: reliability weighted average of all cues; outliers count less."""
    cues = up_cues(cams, Xs, vis, ref)
    names = list(cues)
    V = np.stack([cues[n][0] for n in names])
    w0 = np.array([cues[n][1] for n in names])
    w = w0.copy()
    if mode == "combined":
        for _ in range(10):
            up = w @ V
            up = up / np.linalg.norm(up)
            ang = np.degrees(np.arccos(np.clip(V @ up, -1, 1)))
            w = w0 / (1 + (ang / 10) ** 2)
        label = "combined: " + ", ".join(f"{n} {v:.0%}" for n, v in zip(names, w / w.sum()))
    else:
        order = {"auto": ["feet", "shins", "torso"], "feet": ["feet", "shins", "torso"],
                 "shins": ["shins", "torso"], "torso": ["torso"], "camera": ["camera"]}[mode]
        pick = next((n for n in order if n in cues and cues[n][2]), "camera")
        up = cues[pick][0]
        w = np.array([float(n == pick) for n in names])
        label = {"feet": "plane through heels and toes", "shins": "shins assumed vertical",
                 "torso": "torso assumed vertical", "camera": "reference camera assumed level"}[pick]
    share = w / max(w.sum(), 1e-12)
    report = {n: {"reliability": float(w0[k]), "weight": float(share[k]),
                  "angle_to_chosen_deg": float(np.degrees(np.arccos(np.clip(V[k] @ up, -1, 1))))}
              for k, n in enumerate(names)}
    return up, label, report


def align_world(cams, Xs, vis, ref=0, up_mode="auto"):
    """returns (S, o, cue, report): X_new = S (X - o); cameras are updated in place."""
    hip = np.nanmedian(Xs, axis=0)[[23, 24]].mean(0)
    up, cue, report = estimate_up(cams, Xs, vis, ref, up_mode)
    up = up / np.linalg.norm(up)
    to_cam = cams.center(ref) - hip
    z = to_cam - (to_cam @ up) * up
    z /= np.linalg.norm(z)
    S = np.stack([np.cross(up, z), up, z])
    for c in range(len(cams.names)):
        cams.t[c] = cams.t[c] + cams.R[c] @ hip
        cams.R[c] = cams.R[c] @ S.T
    return S, hip, cue, report


HEAD_AND_FOOT_M = 0.13 + 0.08   # head top above the ears + ankle above the floor


def height_estimate(X):
    """standing height from segment chain (head top ~ +0.13 m above the ears,
    ankle to floor ~ 0.08 m). Rough: +-5 cm at best."""
    d = lambda a, b: np.linalg.norm(np.nanmedian(X[:, a] - X[:, b], axis=0))
    mid = lambda i, j: (X[:, i] + X[:, j]) / 2
    torso = np.nanmedian(np.linalg.norm(mid(11, 12) - mid(23, 24), axis=1))
    neck = np.nanmedian(np.linalg.norm(mid(7, 8) - mid(11, 12), axis=1))
    leg = np.mean([d(23, 25) + d(25, 27), d(24, 26) + d(26, 28)])
    return float(leg + torso + neck + HEAD_AND_FOOT_M)


def scale_factor(cams, X, args_scale):
    kind, val = args_scale
    if kind == "cam_dist":
        a, b, m = val
        i, j = cams.names.index(a), cams.names.index(b)
        return m / np.linalg.norm(cams.center(i) - cams.center(j)), f"measured distance {a}-{b}"
    if kind == "segment":
        a, b, m = val
        d = np.linalg.norm(X[:, POSE_NAMES.index(a)] - X[:, POSE_NAMES.index(b)], axis=1)
        return m / np.nanmedian(d), f"measured segment {a}-{b}"
    if kind == "height":
        # solve s * limbs + allowance = val (the head/foot allowance is fixed)
        return (val - HEAD_AND_FOOT_M) / (height_estimate(X) - HEAD_AND_FOOT_M), "person height"
    return 1.0, "mediapipe world landmarks (anthropometric prior, expect 5-15% error)"


def camera_report(cams, ref=0):
    out = []
    rel = lambda c: np.degrees(np.arctan2(cams.center(c)[0], cams.center(c)[2]))
    for c, name in enumerate(cams.names):
        C = cams.center(c)
        fwd, right = cams.R[c][2], cams.R[c][0]
        level = np.cross(fwd, [0, 1, 0])
        level /= np.linalg.norm(level)
        roll = np.degrees(np.arctan2(np.cross(level, right) @ fwd, level @ right))
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = cams.R[c].T, C
        out.append({
            "name": name, "width": int(cams.W[c]), "height": int(cams.H[c]),
            "fx": float(cams.f[c]), "fy": float(cams.f[c]),
            "cx": float(cams.W[c] / 2), "cy": float(cams.H[c] / 2),
            "fov_x_deg": float(np.degrees(2 * np.arctan(cams.W[c] / 2 / cams.f[c]))),
            "fov_y_deg": float(np.degrees(2 * np.arctan(cams.H[c] / 2 / cams.f[c]))),
            "R_world_to_cam": cams.R[c].tolist(), "t_world_to_cam": cams.t[c].tolist(),
            "cam_to_world": c2w.tolist(), "position_m": C.tolist(),
            "distance_to_hips_m": float(np.linalg.norm(C)),
            "azimuth_deg": float((rel(c) - rel(ref) + 180) % 360 - 180),
            "elevation_deg": float(np.degrees(np.arcsin(C[1] / np.linalg.norm(C)))),
            "pitch_deg": float(np.degrees(np.arcsin(fwd[1]))), "roll_deg": float(roll),
        })
    return out


# ---------------------------------------------------------------- hull + colour
def joint_pos(X, j):
    return X[list(j)].mean(0) if isinstance(j, tuple) else X[j]


def body_segments(X):
    """[(part id, a, b, radius)] in 3D (or 2D if X is 2D); NaN joints skipped."""
    segs = [(i, joint_pos(X, a), joint_pos(X, b), r) for i, (_, a, b, r) in enumerate(BONES)]
    for sl, part in ((LH, "l_hand"), (RH, "r_hand")):
        pid = [b[0] for b in BONES].index(part)
        segs += [(pid, X[sl][a], X[sl][b], 0.03) for a, b in HAND_EDGES]
    return [s for s in segs if np.isfinite(s[1]).all() and np.isfinite(s[2]).all()]


def nearest_part(points, segs, radius_scale=1.0):
    """capsule Voronoi: (part id, signed distance to that capsule surface)"""
    best = np.full(len(points), np.inf)
    lab = np.zeros(len(points), np.uint8)
    for pid, a, b, r in segs:
        ab = b - a
        u = np.clip((points - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
        d = np.linalg.norm(points - a - u[:, None] * ab, axis=1) - r * radius_scale
        m = d < best
        best[m], lab[m] = d[m], pid
    return lab, best


def build_hull(cams, X, masks, cfg: Config):
    """Soft-vote visual hull, restricted to a fat capsule envelope of the skeleton."""
    segs = body_segments(X)
    ends = np.array([p for s in segs for p in s[1:3]])
    lo, hi = ends.min(0) - 0.3, ends.max(0) + 0.3
    axes = [np.arange(l, h, cfg.voxel) for l, h in zip(lo, hi)]
    shape = tuple(len(a) for a in axes)
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    # the envelope is fat and only needs a coarse test (every `step` voxels)
    step = max(1, int(round(0.024 / cfg.voxel)))
    coarse = [a[::step] + (step - 1) / 2 * cfg.voxel for a in axes]
    Gc = np.stack(np.meshgrid(*coarse, indexing="ij"), -1).reshape(-1, 3)
    keep = np.concatenate([nearest_part(Gc[i:i + 200000], segs, cfg.envelope)[1] < 0
                           for i in range(0, len(Gc), 200000)])
    keep = keep.reshape([len(a) for a in coarse])
    for d in range(3):
        keep = np.repeat(keep, step, axis=d)
    keep = keep[:shape[0], :shape[1], :shape[2]].ravel()
    idx = np.nonzero(keep)[0]
    P = G[idx]
    hit, seen = np.zeros(len(P)), np.zeros(len(P))
    k = 2 * cfg.mask_dilate_px + 1
    for c, m in enumerate(masks):
        if m is None:
            continue
        md = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8))
        uv, z = cams.project(c, P)
        u, v = np.round(uv).astype(int).T
        ok = (z > 0.1) & (u >= 0) & (u < cams.W[c]) & (v >= 0) & (v < cams.H[c])
        seen += ok
        hit[ok] += md[v[ok], u[ok]]
    inside = (seen >= 2) & (hit >= np.ceil(cfg.min_view_frac * seen - 1e-9))
    occ = np.zeros(shape, bool)
    occ.ravel()[idx[inside]] = True
    return occ, lo


def surface_points(occ, origin, cfg: Config, seed=0):
    surf = occ & ~ndimage.binary_erosion(occ)
    ijk = np.argwhere(surf)
    smooth = ndimage.gaussian_filter(np.pad(occ.astype(np.float32), 2), 1.2)
    grad = np.stack(np.gradient(smooth), -1)
    n = -grad[tuple((ijk + 2).T)]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if len(ijk) > cfg.max_points:
        sel = np.random.default_rng(seed).choice(len(ijk), cfg.max_points, replace=False)
        ijk, n = ijk[sel], n[sel]
    return origin + ijk * cfg.voxel, n


def colourise(cams, P, N, images, masks, cfg: Config):
    """view- and occlusion-aware colour blending; unseen points copy a neighbour."""
    acc, wsum = np.zeros((len(P), 3)), np.zeros(len(P))
    nview = np.zeros(len(P), np.uint8)
    for c, img in enumerate(images):
        if img is None or masks[c] is None:
            continue
        uv, z = cams.project(c, P)
        u, v = np.round(uv).astype(int).T
        W, H = int(cams.W[c]), int(cams.H[c])
        ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ok[ok] &= masks[c][v[ok], u[ok]]
        # splat z-buffer: cell size matched to the projected voxel size
        cell = max(2, int(np.ceil(cams.f[c] * cfg.voxel / max(np.median(z), .1) * 1.5)))
        zb = np.full((H // cell + 1, W // cell + 1), np.inf)
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        np.minimum.at(zb, (v[inb] // cell, u[inb] // cell), z[inb])
        ok[ok] &= z[ok] <= zb[v[ok] // cell, u[ok] // cell] + 0.035
        view = cams.center(c) - P
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        cos = (view * N).sum(1)
        ok &= cos > 0.15
        w = np.where(ok, np.clip(cos, 0, 1) ** 4, 0)
        acc[ok] += w[ok, None] * img[v[ok], u[ok]]
        wsum += w
        nview += ok.astype(np.uint8)
    col = acc / np.maximum(wsum, 1e-9)[:, None]
    seen = wsum > 0
    if seen.any() and (~seen).any():
        col[~seen] = col[seen][cKDTree(P[seen]).query(P[~seen])[1]]
    return col.astype(np.uint8), nview


def partition_mask(cams, c, X, mask, step=2):
    """2D part map (downsampled): 0 = background, i+1 = BONES[i]. Each mask pixel
    goes to the projected bone with the smallest distance / projected radius."""
    ys, xs = np.nonzero(mask[::step, ::step])
    pix = np.c_[xs, ys].astype(float) * step
    best, lab = np.full(len(pix), np.inf), np.zeros(len(pix), np.uint8)
    for pid, a, b, r in body_segments(X):
        (pa, pb), z = cams.project(c, np.stack([a, b]))
        ab = pb - pa
        u = np.clip((pix - pa) @ ab / max(ab @ ab, 1e-9), 0, 1)
        d = np.linalg.norm(pix - pa - u[:, None] * ab, axis=1)
        depth = z[0] + u * (z[1] - z[0])
        score = d / (cams.f[c] * r / np.maximum(depth, .1))
        m = score < best
        best[m], lab[m] = score[m], pid + 1
    out = np.zeros(mask[::step, ::step].shape, np.uint8)
    out[ys, xs] = lab
    return out


def silhouette_scores(cams, P, masks, voxel):
    """reproject the hull surface into each view and compare with its mask"""
    out = {}
    for c, m in enumerate(masks):
        if m is None or not len(P):
            continue
        uv, z = cams.project(c, P)
        r = max(1, int(cams.f[c] * voxel / np.median(z)))
        W, H = int(cams.W[c]), int(cams.H[c])
        im = np.zeros((H, W), np.uint8)
        u, v = np.round(uv).astype(int).T
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        im[v[ok], u[ok]] = 1
        im = cv2.morphologyEx(cv2.dilate(im, np.ones((r + 2, r + 2), np.uint8)),
                              cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool)
        out[cams.names[c]] = {
            "iou": float((im & m).sum() / max((im | m).sum(), 1)),
            "mask_covered": float((im & m).sum() / max(m.sum(), 1)),
            "hull_inside_mask": float((im & m).sum() / max(im.sum(), 1))}
    return out


# ---------------------------------------------------------------- images
def synthetic_image(mask, cam_index):
    """test frame: per-camera background, striped foreground with another hue"""
    H, W = mask.shape
    bg = [(60, 40, 40), (40, 60, 40), (40, 40, 60), (60, 60, 30)][cam_index % 4]
    fg = [(230, 80, 60), (60, 200, 90), (70, 120, 240), (240, 200, 40)][cam_index % 4]
    img = np.empty((H, W, 3), np.uint8)
    img[:] = bg
    stripes = ((np.arange(H) // 60) % 2 == 0)[:, None]
    img[mask] = fg
    img[mask & stripes] = (np.array(fg) * 0.6).astype(np.uint8)
    return img


class FrameSource:
    """RGB frames for colouring only. Without videos, synthetic test images."""

    def __init__(self, videos, names, record_counts):
        self.caps, self.next = {}, {}
        for name, v, n_rec in zip(names, videos or [], record_counts):
            cap = cv2.VideoCapture(str(v))
            if not cap.isOpened():
                raise IOError(f"cannot open {v}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.caps[name] = (cap, fps, count, count == n_rec)

    def info(self):
        return {n: {"fps": v[1], "frames": v[2], "one_record_per_frame": v[3]}
                for n, v in self.caps.items()}

    def get(self, c, name, record, source_ms, mask):
        if name not in self.caps:
            return synthetic_image(mask, c)
        cap, fps, count, exact = self.caps[name]
        # record i = video frame i when the counts agree, else go by this
        # camera's own timestamp and frame rate
        i = record if exact else int(round(source_ms * fps / 1000))
        i = min(max(i, 0), count - 1)
        if self.next.get(name) != i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        self.next[name] = i + 1 if ok else None
        if not ok:
            return None
        if img.shape[:2] != mask.shape:
            raise ValueError(f"{name}: video is {img.shape[:2]}, masks are {mask.shape}; "
                             "check rotation metadata")
        return img[..., ::-1]


# ---------------------------------------------------------------- export
def clean(o):
    """JSON safe: numpy -> python, NaN -> null"""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_ply(path, P, col, N):
    dt = [(k, "<f4") for k in "x y z nx ny nz".split()] + [(k, "u1") for k in ("red", "green", "blue")]
    a = np.empty(len(P), dt)
    for i, k in enumerate("xyz"):
        a[k], a["n" + k] = P[:, i], N[:, i]
    for i, k in enumerate(("red", "green", "blue")):
        a[k] = col[:, i]
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(P)
    head += "".join(f"property {'float' if t == '<f4' else 'uchar'} {k}\n" for k, t in dt)
    with open(path, "wb") as fh:
        fh.write((head + "end_header\n").encode())
        fh.write(a.tobytes())


def write_colmap(folder, cams, P, col):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "cameras.txt", "w") as fc, open(folder / "images.txt", "w") as fi:
        for c, n in enumerate(cams.names):
            fc.write(f"{c + 1} PINHOLE {cams.W[c]} {cams.H[c]} {cams.f[c]} {cams.f[c]} "
                     f"{cams.W[c] / 2} {cams.H[c] / 2}\n")
            q = Rotation.from_matrix(cams.R[c]).as_quat()
            fi.write(f"{c + 1} {q[3]} {q[0]} {q[1]} {q[2]} "
                     f"{' '.join(map(str, cams.t[c]))} {c + 1} {n}.png\n\n")
    with open(folder / "points3D.txt", "w") as fp:
        for i, (p, k) in enumerate(zip(P, col)):
            fp.write(f"{i + 1} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {k[0]} {k[1]} {k[2]} 0\n")


# ---------------------------------------------------------------- temporal statistics
def temporal_stats(stamps, Xs, errs, cams, frames, flags):
    runs = tmp.segments(stamps)
    X = np.array(Xs)
    out = {"n_frames": len(X), "flagged_frames": {str(t): f for t, f in zip(stamps, flags) if f}}
    rep = np.array(errs)    # F,C,J
    with np.errstate(all="ignore"):
        out["reprojection_px_median"] = {n: float(np.nanmedian(rep[:, c]))
                                         for c, n in enumerate(cams.names)}
    det = lambda attr: {n: float(np.mean([attr(fr, c) for fr in frames]))
                        for c, n in enumerate(cams.names)}
    out["detection_rate"] = {
        "pose": det(lambda fr, c: fr.conf[c, :33].max() > 0),
        "left_hand": det(lambda fr, c: fr.conf[c, LH].max() > 0),
        "right_hand": det(lambda fr, c: fr.conf[c, RH].max() > 0),
        "face": det(lambda fr, c: fr.face[c] is not None),
        "mask": det(lambda fr, c: fr.masks[c] is not None)}
    if len(X) < 3:
        out["note"] = "need >= 3 frames for temporal noise"
        return out
    # second difference removes smooth motion; /sqrt(6) recovers white-noise sigma
    with np.errstate(all="ignore"):
        jit = tmp.jitter(X, runs)
    out["joint_jitter_m"] = {POSE_NAMES[j]: float(np.linalg.norm(jit[j])) for j in range(33)}
    out["bone_length_m"] = {}
    for a, b in RIGID:
        L = np.linalg.norm(X[:, a] - X[:, b], axis=1)
        out["bone_length_m"][f"{POSE_NAMES[a]}-{POSE_NAMES[b]}"] = {
            "median": float(np.nanmedian(L)), "std": float(np.nanstd(L))}
    out["landmark_jitter_px"] = {}
    for c, n in enumerate(cams.names):
        uv = np.stack([np.where(fr.conf[c, :33, None] > 0.3, fr.uv[c, :33], np.nan) for fr in frames])
        with np.errstate(all="ignore"):
            j2 = np.linalg.norm(tmp.jitter(uv, runs), axis=1)
        out["landmark_jitter_px"][n] = {POSE_NAMES[k]: float(j2[k]) for k in range(33)}
    return out


def per_frame_camera_noise(frames, cams, max_n=200):
    """spread of each camera's orientation relative to the reference when
    estimated from one frame's torso-weighted world landmarks only"""
    out = {}
    for c in range(1, len(cams.names)):
        devs = []
        for fr in frames[::max(1, len(frames) // max_n)]:
            w = fr.conf[0, :33] * fr.conf[c, :33]
            if (w > 0.3).sum() < 6:
                continue
            R = robust_rotation(fr.world[0, :33], fr.world[c, :33], w + 1e-9)
            devs.append(Rotation.from_matrix(R @ (cams.R[c] @ cams.R[0].T).T).magnitude())
        if devs:
            d = np.degrees(devs)
            out[cams.names[c]] = {"mediapipe_only_error_deg_median": float(np.median(d)),
                                  "p90": float(np.percentile(d, 90))}
    return out


# ---------------------------------------------------------------- pipeline
def export_dataset(out, cams, frames, source, names, stamps):
    """per frame images + masks and a nerfstudio style transforms.json with time"""
    entries = []
    t0, t1 = stamps[0], max(stamps[-1], stamps[0] + 1)
    for n in names:
        for sub in ("images", "masks"):
            (out / "dataset" / sub / n).mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(frames):
        for c, n in enumerate(names):
            if fr.masks[c] is None:
                continue
            mask = decode_mask(fr.masks[c])
            img = source.get(c, n, fr.index[c], fr.source_ms[c], mask)
            if img is None:
                continue
            stem = f"{n}/{i:06d}"
            cv2.imwrite(str(out / "dataset" / "images" / f"{stem}.jpg"), np.ascontiguousarray(img[..., ::-1]))
            cv2.imwrite(str(out / "dataset" / "masks" / f"{stem}.png"), mask.astype(np.uint8) * 255)
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = cams.R[c].T, cams.center(c)
            c2w[:3, 1:3] *= -1                      # OpenCV -> OpenGL camera axes
            entries.append({"file_path": f"images/{stem}.jpg", "mask_path": f"masks/{stem}.png",
                            "time": (fr.timestamp_ms - t0) / (t1 - t0), "camera": n,
                            "fl_x": cams.f[c], "fl_y": cams.f[c],
                            "cx": cams.W[c] / 2, "cy": cams.H[c] / 2,
                            "w": cams.W[c], "h": cams.H[c], "transform_matrix": c2w})
    (out / "dataset" / "transforms.json").write_text(json.dumps(clean(
        {"camera_model": "OPENCV", "frames": entries})))


def find_videos(inputs, names, videos):
    """pair each camera with a video by name (longest names first so that
    'front-low' is not taken by 'front'); falls back to the given order"""
    if not videos:
        return None
    key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    left, got = list(videos), {}
    for n in sorted(names, key=len, reverse=True):
        for v in left:
            if key(Path(v).stem).endswith(key(n)):
                got[n] = v
                left.remove(v)
                break
    if len(got) == len(names):
        return [got[n] for n in names]
    if len(videos) == len(inputs):
        print("warning: videos not matched by name, assuming the same order as --inputs")
        return list(videos)
    raise ValueError("could not pair videos with cameras")


def run(inputs, out_dir, metadata=None, videos=None, cfg=None, scale=("none", None),
        up_mode="auto", max_frames=None, hull_every=1, reference=None, sync="auto",
        camera_estimate="joint", save_images=False):
    cfg = cfg or Config()
    if cfg.camera_motion != "static":
        raise NotImplementedError("moving cameras are not supported yet; only --camera-motion static")
    # joints that no camera saw (e.g. a missing hand) are NaN by design
    warnings.filterwarnings("ignore", r"(All-NaN|Mean of empty|Degrees of freedom)", RuntimeWarning)
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    metas = [file_metadata(p) for p in inputs]
    names = camera_names(inputs, metas)
    if len(set(names)) != len(names):
        raise ValueError(f"camera names are not unique: {names}")
    videos = find_videos(inputs, names, videos)
    # reference camera = the plainest "front" view; it defines azimuth zero
    rank = lambda i: (names[i] != reference if reference else 0,
                      parse_hint(names[i]) != (0.0, None), "front" not in names[i].lower(), names[i])
    order = sorted(range(len(inputs)), key=rank)
    inputs, names, metas = [[v[i] for i in order] for v in (inputs, names, metas)]
    videos = [videos[i] for i in order] if videos else None
    hints = [parse_hint(n) for n in names]
    if hints[0][0] is not None:
        hints = [((None if a is None else (a - hints[0][0] + 180) % 360 - 180), e) for a, e in hints]

    seqs = [load_records(p) for p in inputs]
    shared = json.loads(Path(metadata).read_text())["size"] if metadata else None
    sizes = [image_size(m, q, shared) for m, q in zip(metas, seqs)]
    W, H = np.array(sizes).T
    tracks = [parse_track(q, *wh) for q, wh in zip(seqs, sizes)]
    preprocessing = {}
    for n, tr in zip(names, tracks):
        preprocessing[n] = {"left_right_swaps_over_time": tmp.repair_left_right(tr),
                            "glitched_landmark_fraction": tmp.downweight_glitches(tr)}
    offsets = [0.0] * len(names)
    dt_ref = tmp.period(tracks[0])
    for c, n in enumerate(names):
        preprocessing[n]["record_fps"] = 1000 / tmp.period(tracks[c])
        if c and sync == "auto":
            offsets[c], preprocessing[n]["sync_correlation"], at_limit = tmp.estimate_offset(
                tracks[0], tracks[c], cfg.max_offset_frames * dt_ref)
            preprocessing[n]["offset_at_search_limit"] = at_limit
            if at_limit:
                print(f"warning: {n}: best clock offset is at the search limit; "
                      "consider a larger --max-offset-frames")
        preprocessing[n]["time_offset_ms"] = offsets[c]
    frames, skipped = make_frames(tracks, offsets, 0, cfg)
    frames = frames[:max_frames]
    if not frames:
        raise ValueError("no timestamp is seen by two or more cameras")
    print(f"cameras: {names}\nclock offsets (ms): {offsets}")
    if skipped:
        print(f"skipped {len(skipped)} timestamps with landmarks in fewer than 2 cameras")
    source = FrameSource(videos, names, [len(q) for q in seqs])

    log(f"calibrating cameras; {len(frames)} synchronised timestamps available")
    cams, bones = calibrate(frames, names, W, H, cfg, hints)
    windows = None
    if cfg.diagnostics or camera_estimate == "average":
        log("camera noise across time windows")
        windows = window_analysis(frames, cams, bones, cfg)
    camera_noise = summarise_windows(windows, cams) if windows else None
    if windows and camera_estimate == "average":
        averaged_cameras(windows, cams)

    log("triangulating joints")
    Xs, errs, views, flags = [], [], [], []
    for i, fr in enumerate(frames):
        X, err, nv, fl = triangulate_frame(cams, fr, bones, cfg)
        Xs.append(X); errs.append(err); views.append(nv); flags.append(fl)
        if (i + 1) % 20 == 0:
            log(f"triangulated {i + 1}/{len(frames)}")
    Xs = np.array(Xs)

    vis = np.mean([np.sort(f.conf, axis=0)[-2] for f in frames], axis=0)   # seen by 2+ views
    S, origin, up_source, up_report = align_world(cams, Xs, vis, 0, up_mode)
    Xs = (Xs - origin) @ S.T

    floor_y = float(np.nanpercentile(Xs[:, [27, 28, 29, 30, 31, 32], 1], 10) - 0.04)
    s, scale_src = scale_factor(cams, Xs, scale)
    Xs *= s; floor_y *= s
    cams.t *= s
    cams.std["position_m"] = [v * s for v in cams.std.get("position_m", [])]
    if camera_noise:
        for v in camera_noise["cameras"].values():
            v["position_std_m"] *= s
            v["mean_position_vs_joint_m"] *= s
    bones = {k: v * s for k, v in bones.items()}
    smoothed = tmp.smooth(Xs, tmp.segments([f.timestamp_ms for f in frames]), cfg.smooth_window)

    log("building hulls and writing outputs")
    index, volumes, heights = [], [], []
    prev_masks = [None] * len(names)
    mask_iou = [[] for _ in names]
    for i, fr in enumerate(frames):
        X = Xs[i]
        est = {"joints_world_m": X, "joints_smoothed_m": smoothed[i], "flags": flags[i]}
        if cfg.diagnostics:
            est.update({"joint_views": views[i],
                        "reprojection_error_px": {n: errs[i][c] for c, n in enumerate(names)},
                        "observed_2d_px": {n: fr.uv[c] for c, n in enumerate(names)},
                        "observed_confidence": {n: fr.conf[c] for c, n in enumerate(names)},
                        "projected_2d_px": {n: cams.project(c, X)[0] for c, n in enumerate(names)},
                        "source_record": {n: fr.index[c] for c, n in enumerate(names)},
                        "source_ms": {n: fr.source_ms[c] for c, n in enumerate(names)}})
        if i and i % 10 == 0:
            log(f"hull/output {i}/{len(frames)}")
        have_face = [c for c in range(len(names)) if fr.face[c] is not None]
        if cfg.diagnostics and len(have_face) >= 2:
            uvs = np.stack([f if f is not None else np.zeros((478, 2)) for f in fr.face])
            F3, ferr = triangulate_dlt(cams, uvs, [c in have_face for c in range(len(names))])
            F3[ferr > 30] = np.nan
            est["face_world_m"] = F3
            est["face_reprojection_rms_px"] = float(np.median(ferr))
        masks = [decode_mask(m) if m else None for m in fr.masks]
        if i and fr.timestamp_ms - frames[i - 1].timestamp_ms > 1.5 * dt_ref:
            prev_masks = [None] * len(names)          # do not compare across a gap
        for c, m in enumerate(masks):
            if m is not None and prev_masks[c] is not None:
                mask_iou[c].append((m & prev_masks[c]).sum() / max((m | prev_masks[c]).sum(), 1))
            prev_masks[c] = m
        stem = f"frame_{i:06d}"
        if i % hull_every == 0:
            body = smoothed[i]
            occ, lo = build_hull(cams, body, masks, cfg)
            P, N = surface_points(occ, lo, cfg)
            imgs = [source.get(c, n, fr.index[c], fr.source_ms[c], masks[c])
                    if masks[c] is not None else None for c, n in enumerate(names)]
            col, nview = colourise(cams, P, N, imgs, masks, cfg)
            arrays = {"points": P.astype(np.float32), "normals": N.astype(np.float32),
                      "colors": col, "n_views": nview}
            # vertical extent of the carved hull (includes the mask dilation)
            ys = lo[1] + np.nonzero(occ.any((0, 2)))[0] * cfg.voxel
            top, bottom = (float(ys[-1]), float(ys[0])) if len(ys) else (np.nan, np.nan)
            heights.append((top - bottom + cfg.voxel, top - floor_y))
            sil = None
            if cfg.diagnostics:
                sil = silhouette_scores(cams, P, masks, cfg.voxel)
                arrays.update({"part": nearest_part(P, body_segments(body))[0],
                               "occupancy": np.packbits(occ), "occupancy_shape": np.array(occ.shape),
                               "occupancy_origin": lo, "voxel": cfg.voxel})
                for c, n in enumerate(names):
                    if masks[c] is None:
                        continue
                    arrays[f"mask_{n}"] = np.packbits(masks[c])
                    arrays[f"parts2d_{n}"] = partition_mask(cams, c, body, masks[c])
                    if imgs[c] is not None:
                        arrays[f"thumb_{n}"] = cv2.resize(np.ascontiguousarray(imgs[c]),
                                                          (int(W[c]) // 3, int(H[c]) // 3))
            np.savez_compressed(out / "frames" / f"{stem}.npz", **arrays)
            write_ply(out / "frames" / f"{stem}.ply", P, col, N)
            vol = float(occ.sum() * cfg.voxel ** 3)
            volumes.append(vol)
            est["hull"] = {"arrays": f"{stem}.npz", "ply": f"{stem}.ply", "n_points": len(P),
                           "volume_m3": vol, "height_m": heights[-1][0]}
            if sil:
                est["hull"]["silhouette_agreement"] = sil
            if i == 0:
                write_colmap(out / "colmap", cams, P, col)
                for c, n in enumerate(names if save_images else []):
                    for sub, im in (("images", imgs[c]), ("masks", masks[c])):
                        if im is not None:
                            (out / "colmap" / sub).mkdir(exist_ok=True)
                            im = im[..., ::-1] if sub == "images" else im.astype(np.uint8) * 255
                            cv2.imwrite(str(out / "colmap" / sub / f"{n}.png"), np.ascontiguousarray(im))
        (out / "frames" / f"{stem}.json").write_text(json.dumps(clean(
            {"timestamp_ms": fr.timestamp_ms, "estimates": est})))
        index.append(f"frames/{stem}.json")
        if (i + 1) % 20 == 0:
            print(f"  hull {i + 1}/{len(frames)}")
    if save_images and videos:
        export_dataset(out, cams, frames, source, names, [f.timestamp_ms for f in frames])

    stats = temporal_stats([f.timestamp_ms for f in frames], Xs, errs, cams, frames, flags)
    stats["camera_over_time"] = camera_noise
    if cfg.diagnostics:
        stats["mask_frame_to_frame_iou_median"] = {
            n: float(np.median(v)) for n, v in zip(names, mask_iou) if v}
    else:
        stats = {k: stats[k] for k in ("reprojection_px_median", "flagged_frames", "camera_over_time")
                 if k in stats}
    hull_h = np.array(heights) if heights else np.full((1, 2), np.nan)
    height = {"estimated_standing_m": height_estimate(Xs),
              "hull_median_m": float(np.median(hull_h[:, 0])),
              "hull_range_m": [float(hull_h[:, 0].min()), float(hull_h[:, 0].max())],
              "hull_top_above_floor_m": float(np.median(hull_h[:, 1]))}
    report = camera_report(cams, 0)
    hint_check = {}
    for cam, (az, el) in zip(report[1:], hints[1:]):
        if az is not None:
            diff = (cam["azimuth_deg"] - az + 180) % 360 - 180
            hint_check[cam["name"]] = {"expected_azimuth_deg": az, "got_deg": cam["azimuth_deg"],
                                       "consistent": bool(abs(diff) < 60 and (az == 0 or az * cam["azimuth_deg"] > 0))}
    rel = getattr(cams, "reliability", np.ones((len(names), N_JOINT)))
    scene = {
        "conventions": {"world": "metres, Y up, origin at median hip centre, +Z towards reference camera, +X subject's left when facing it",
                        "camera": "OpenCV; x_cam = R @ X_world + t"},
        "reference_camera": names[0], "camera_motion": cfg.camera_motion,
        "diagnostics": cfg.diagnostics,
        "videos": source.info(), "skipped_timestamps_ms": skipped,
        "cameras": report, "camera_uncertainty_1sigma": cams.std,
        "camera_estimate": camera_estimate, "name_hint_check": hint_check,
        "preprocessing": preprocessing, "up_source": up_source, "up_cues": up_report,
        "scale": {"factor_applied": float(s), "source": scale_src,
                  "estimated_person_height_m": height["estimated_standing_m"]},
        "height": height,
        "floor_y_m": floor_y,
        "landmark_weights": {POSE_NAMES[j]: float(joint_weight_array(cfg.joint_weights)[j]) for j in range(33)},
        "learned_reliability": {n: {POSE_NAMES[j]: float(rel[c, j]) for j in range(33)}
                                for c, n in enumerate(names)},
        "bone_length_priors_m": {f"{POSE_NAMES[a]}-{POSE_NAMES[b]}": v for (a, b), v in bones.items()},
        "part_names": [b[0] for b in BONES], "joint_names_pose": POSE_NAMES,
        "statistics": stats, "frames": index,
    }
    # extra output only: body, hands and face contours as landmarks JSON
    log("fitting 3D hands and face")
    name = scene_name(Path(inputs[0]).absolute()).replace("\\", "/").split("/")[-1] or "scene"
    scene["skeleton_file"] = f"{name}.skeleton3d.json"
    scene["skeleton_frames"] = export_skeleton(
        out / scene["skeleton_file"], [Path(p) for p in inputs], seqs, frames, cams,
        smoothed[:, :N_POSE], clean(scene), s, HAND_EDGES, cfg.smooth_window, log=log,
        hand_smoothing=cfg.hand_smoothing,
        face_threshold=cfg.face_threshold, raw_body=Xs[:, :N_POSE],
        arm_shake_m=cfg.arm_shake_m)
    (out / "scene.json").write_text(json.dumps(clean(scene), indent=1))
    log("done")
    return scene


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, help="one JSON/JSONL per camera")
    ap.add_argument("--metadata")
    ap.add_argument("--videos", nargs="+", help="matched to cameras by name; omit for synthetic colours")
    ap.add_argument("--reference", help="camera name that defines azimuth 0 (default: front)")
    ap.add_argument("--sync", choices=["auto", "off"], default="auto")
    ap.add_argument("--max-offset-frames", type=float, default=Config.max_offset_frames,
                    help="largest clock offset searched, in reference-camera frames")
    ap.add_argument("--max-gap-frames", type=int, default=Config.max_gap_frames,
                    help="landmark dropouts longer than this are skipped, not interpolated")
    ap.add_argument("--fps", type=float, help="output timeline rate (default: reference camera)")
    ap.add_argument("--camera-motion", choices=["static", "moving"], default="static",
                    help="'moving' is reserved and not implemented")
    ap.add_argument("--camera-estimate", choices=["joint", "average"], default="joint",
                    help="joint solve over the clip, or average of per-window solves")
    ap.add_argument("--weights", help='JSON overriding landmark weights, e.g. {"knee":0.2,"left_wrist":1}')
    ap.add_argument("--save-images", action="store_true",
                    help="also write video frames and masks as jpg/png (dataset/ needs --videos, "
                         "plus colmap/images and colmap/masks); large, so off by default")
    ap.add_argument("--diagnostics", action="store_true",
                    help="extra analysis not needed for 4DGS: noise over time, debug arrays, "
                         "body part labels, face points, figures in mp4dgs_viz.py")
    ap.add_argument("--out", default="out")
    ap.add_argument("--focal-px", nargs="+", help="known focal: one number, or name=px for each camera")
    ap.add_argument("--focal-prior", type=float, default=Config.focal_prior,
                    help="prior focal length / long image side")
    ap.add_argument("--per-camera-focal", action="store_true",
                    help="estimate one focal per camera (different devices or zoom)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--scale-cam-dist", nargs=3, metavar=("CAM_A", "CAM_B", "METRES"))
    g.add_argument("--scale-segment", nargs=3, metavar=("JOINT_A", "JOINT_B", "METRES"))
    g.add_argument("--scale-height", type=float, metavar="METRES")
    ap.add_argument("--up", choices=["auto", "combined", "feet", "shins", "torso", "camera"], default="auto",
                    help="gravity cue; 'camera' if the front camera is known to be level")
    ap.add_argument("--silhouette-sigma", type=float, default=Config.silhouette_sigma,
                    help="px noise of the mask tangency constraint, 0 disables it")
    ap.add_argument("--starts", type=int, default=Config.starts)
    ap.add_argument("--voxel", type=float, default=Config.voxel)
    ap.add_argument("--mask-dilate-px", type=int, default=Config.mask_dilate_px)
    ap.add_argument("--min-view-frac", type=float, default=Config.min_view_frac)
    ap.add_argument("--calib-frames", type=int, default=Config.calib_frames)
    ap.add_argument("--hand-smoothing", type=float, default=Config.hand_smoothing,
                    help="skeleton JSON: above 1 gives steadier hands, below 1 keeps more "
                         "quick finger motion (default 1)")
    ap.add_argument("--arm-shake-cm", type=float, default=Config.arm_shake_m * 100,
                    help="skeleton JSON: keep arm shakes bigger than about this (default 1.5); "
                         "100 = smooth arms like the frame files")
    ap.add_argument("--face-threshold", type=float, default=Config.face_threshold,
                    help="skeleton JSON: lower keeps more lip motion and jitter (default 3)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--hull-every", type=int, default=1)
    a = ap.parse_args(argv)
    scale = ("none", None)
    if a.scale_cam_dist:
        scale = ("cam_dist", (*a.scale_cam_dist[:2], float(a.scale_cam_dist[2])))
    elif a.scale_segment:
        scale = ("segment", (*a.scale_segment[:2], float(a.scale_segment[2])))
    elif a.scale_height:
        scale = ("height", a.scale_height)
    focal = None
    if a.focal_px:
        focal = {k: float(v) for k, v in (x.split("=") for x in a.focal_px)} \
            if "=" in a.focal_px[0] else float(a.focal_px[0])
    cfg = Config(focal_px=focal, focal_prior=a.focal_prior, max_offset_frames=a.max_offset_frames,
                 max_gap_frames=a.max_gap_frames, fps=a.fps, camera_motion=a.camera_motion,
                 per_camera_focal=a.per_camera_focal, voxel=a.voxel,
                 mask_dilate_px=a.mask_dilate_px, min_view_frac=a.min_view_frac,
                 calib_frames=a.calib_frames, silhouette_sigma=a.silhouette_sigma,
                 starts=a.starts, diagnostics=a.diagnostics, hand_smoothing=a.hand_smoothing, face_threshold=a.face_threshold,
                 arm_shake_m=a.arm_shake_cm / 100,
                 joint_weights=json.loads(Path(a.weights).read_text()) if a.weights else None)
    scene = run(a.inputs, a.out, a.metadata, a.videos, cfg, scale, a.up, a.max_frames, a.hull_every,
                a.reference, a.sync, a.camera_estimate, a.save_images)
    print(f"\n{'cam':12}{'azim':>8}{'elev':>8}{'roll':>8}{'dist m':>8}{'focal':>8}{'reproj px':>11}")
    for c in scene["cameras"]:
        print(f"{c['name']:12}{c['azimuth_deg']:8.1f}{c['elevation_deg']:8.1f}{c['roll_deg']:8.1f}"
              f"{c['distance_to_hips_m']:8.2f}{c['fx']:8.0f}"
              f"{scene['statistics']['reprojection_px_median'][c['name']]:11.1f}")
    h = scene["height"]
    print(f"\nperson height: {h['estimated_standing_m']:.2f} m standing (from limb lengths)")
    print(f"hull height:   {h['hull_median_m']:.2f} m median, {h['hull_range_m'][0]:.2f}-"
          f"{h['hull_range_m'][1]:.2f} m over time")
    print("scale:", scene["scale"]["source"])
    print("up:", scene["up_source"])
    ms = scene["camera_uncertainty_1sigma"]["multi_start"]
    print(f"calibration: {ms['within_1pct_of_best']}/{ms['starts']} starts reach the best solution, "
          f"rotation spread {ms['max_rotation_spread_deg']:.1f} deg")
    u = scene["camera_uncertainty_1sigma"]
    for k in ("silhouette_tangency_px_median",):
        if u.get(k) is not None:
            print(f"{k}: {u[k]:.2f}")
    wn = scene["statistics"]["camera_over_time"]
    if wn:
        for n, v in wn["cameras"].items():
            print(f"window-to-window noise {n}: {v['rotation_std_deg']:.1f} deg, {v['position_std_m']:.3f} m")
    k = scene["skeleton_frames"]
    print(f"3D landmarks: {Path(a.out) / scene['skeleton_file']}\n  frames with "
          f"body {k['pose']}, left hand {k['left_hand']}, right hand {k['right_hand']}, "
          f"face {k['face']} (of {len(scene['frames'])})")
    print("outputs in", a.out)


if __name__ == "__main__":
    main()
