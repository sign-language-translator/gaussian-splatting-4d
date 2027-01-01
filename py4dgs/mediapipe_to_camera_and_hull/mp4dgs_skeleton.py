"""3D world landmarks (body, hands, face contours) as one JSON in the layout of
the input files. Runs after the pipeline; it reads the solved cameras and body
and changes nothing else.

Body: the smoothed skeleton of the pipeline, except that quick movements of
the arms are kept (see lively_arms).
Hands: a rough fit per timestamp to every camera that sees the hand (fixed
cameras, a 3D shape prior from MediaPipe, an anchor on the body wrist), then an
anatomical hand fitted over time (mp4dgs_hand).
Face: fitted per timestamp the same way, then head movement and expression are
handled separately (see smooth_face).
A part that cannot be supported by the observations is left as an empty list.
"""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d

import mp4dgs_temporal as tmp
from mp4dgs_hand import Hand, _kabsch, fit_sequence
from mp4dgs_height import scene_name

HANDS = {"left": (slice(33, 54), 15, 13), "right": (slice(54, 75), 16, 14)}   # joints, wrist, elbow
ARMS = ([13, 15, 17, 19, 21], [14, 16, 18, 20, 22])          # elbow and below, per side
NOSE_TIP = 4                              # face mesh id that matches the pose nose
FRUSTUM_DEPTH_M = 0.18


# ---------------------------------------------------------------- fitting one part
def fit_part(cams, views, anchor_index, anchor, bones=(), sigma_shape=0.01,
             sigma_anchor=0.025, sigma_px=6.0, sigma_offset=10.0, iterations=8):
    """views: [(camera, uv (N,2), shape (N,3) centred, world axes, weight)].
    Each camera also gets a small 2D offset, which absorbs its calibration error
    so that the part keeps its shape. Returns (X, {camera: (error px, offset px)})."""
    V, N = len(views), len(views[0][1])
    shapes = np.stack([v[2] for v in views])
    weights = np.array([v[4] for v in views])
    start = (weights[:, None, None] * shapes).sum(0) / weights.sum()
    X = anchor + start - start[anchor_index]
    d = np.zeros((V, 2))
    rows = np.arange(N)
    I3 = np.eye(3)
    for _ in range(iterations):
        # normal equations: a 3x3 block per point, plus camera offsets
        D = np.tile(I3 * 1e-6, (N, 1, 1))
        gx = np.zeros((N, 3))
        Hxo, Hoo, go = np.zeros((N, 3, 2 * V)), np.eye(2 * V) * 1e-6, np.zeros(2 * V)
        shape_w = np.zeros(N)
        for k, (c, uv, shape, _, w) in enumerate(views):
            px = cams.px(c)
            Xc = X @ cams.R[c].T + cams.t[c]
            z = np.maximum(Xc[:, 2], 0.05)
            ray = Xc[:, :2] / z[:, None]
            r = (ray * cams.f[c] + cams.centre[c] + d[k] - uv) / (sigma_px * px)
            rw = w / (1 + (r ** 2).sum(1) / 4)                      # robust weight
            A = np.zeros((N, 2, 3))
            A[:, 0, 0] = A[:, 1, 1] = cams.f[c] / z
            A[:, :, 2] = -ray * (cams.f[c] / z)[:, None]
            J = (A @ cams.R[c]) / (sigma_px * px)
            off = slice(2 * k, 2 * k + 2)
            D += np.einsum("nri,nrj,n->nij", J, J, rw)
            gx += np.einsum("nri,nr,n->ni", J, r, rw)
            Hxo[:, :, off] = (J * (rw / (sigma_px * px))[:, None, None]).transpose(0, 2, 1)
            Hoo[off, off] += np.eye(2) * (rw.sum() / (sigma_px * px) ** 2 + 1 / (sigma_offset * px) ** 2)
            go[off] = (r * rw[:, None]).sum(0) / (sigma_px * px) + d[k] / (sigma_offset * px) ** 2
            # 3D shape seen by this camera (translation free)
            e = (X - X.mean(0) - shape) / sigma_shape
            ew = w / (1 + (e ** 2).sum(1) / 9)
            shape_w += ew / sigma_shape ** 2
            pull = ew[:, None] * e
            gx += (pull - pull.mean(0)) / sigma_shape
        D += shape_w[:, None, None] * I3
        D[anchor_index] += I3 / sigma_anchor ** 2
        gx[anchor_index] += (X[anchor_index] - anchor) / sigma_anchor ** 2
        # the centring couples all points, but only through these 6 directions
        U = np.concatenate([np.tile(I3, (N, 1, 1)), shape_w[:, None, None] * I3], 2)   # N,3,6
        K = np.block([[I3 * shape_w.sum() / N ** 2, -I3 / N], [-I3 / N, np.zeros((3, 3))]])
        rhs = np.concatenate([gx[:, :, None], Hxo], 2)                                 # N,3,1+2V
        if bones:                               # small part: solve densely
            H = np.zeros((3 * N, 3 * N))
            for a in range(3):
                for b in range(3):
                    H[3 * rows + a, 3 * rows + b] += D[:, a, b]
            Uf = U.reshape(3 * N, 6)
            H += Uf @ K @ Uf.T
            for (a, b), length in bones:
                u = X[a] - X[b]
                dist = max(np.linalg.norm(u), 1e-9)
                u = u / dist / 0.006
                res = (dist - length) / 0.006
                for p, sp in ((a, 1), (b, -1)):
                    rhs[p, :, 0] += sp * u * res
                    for q, sq in ((a, 1), (b, -1)):
                        H[3 * p:3 * p + 3, 3 * q:3 * q + 3] += sp * sq * np.outer(u, u)
            Z = np.linalg.solve(H, rhs.reshape(3 * N, -1))
        else:                                   # Woodbury: cost linear in N
            sol = np.linalg.solve(D, np.concatenate([rhs, U], 2))
            Z0, Di_U = sol[..., :-6].reshape(3 * N, -1), sol[..., -6:].reshape(3 * N, 6)
            Uf = U.reshape(3 * N, 6)
            core = np.linalg.solve(np.eye(6) + K @ (Uf.T @ Di_U), K @ (Uf.T @ Z0))
            Z = Z0 - Di_U @ core
        hxo = Hxo.reshape(3 * N, 2 * V)
        do = -np.linalg.solve(Hoo - hxo.T @ Z[:, 1:], go - hxo.T @ Z[:, 0])
        dx = -(Z[:, 0] + Z[:, 1:] @ do).reshape(N, 3)
        X = X + dx
        d = d + do.reshape(V, 2)
        if np.abs(dx).max() < 5e-5:             # 0.05 mm
            break
    quality = {}
    for k, (c, uv, *_rest) in enumerate(views):
        p = cams.project(c, X)[0]
        quality[c] = (float(np.median(np.linalg.norm(p + d[k] - uv, axis=1)) / cams.px(c)),
                      float(np.linalg.norm(d[k]) / cams.px(c)))
    return X, quality


def fit_reliable(cams, views, max_error_px, max_offset_px, **kw):
    """fit, dropping the worst camera until the remaining ones agree; else None"""
    views = list(views)
    while views:
        X, quality = fit_part(cams, views, **kw)
        bad = [(max(e / max_error_px, o / max_offset_px), c) for c, (e, o) in quality.items()]
        worst, cam = max(bad)
        if worst <= 1:
            return X, [c for c, *_ in views]
        views = [v for v in views if v[0] != cam]
    return None, []


# ---------------------------------------------------------------- observations
def hand_views(cams, fr, body, side, scale):
    """cameras that see this hand. A detection belongs to the body wrist it is
    next to, whatever label MediaPipe gave it."""
    _, wrist, elbow = HANDS[side]
    other = HANDS["right" if side == "left" else "left"][1]
    views = []
    if not np.isfinite(body[[wrist, elbow]]).all():
        return views
    for c in range(len(cams.names)):
        (pw, pe, po), z = cams.project(c, body[[wrist, elbow, other]])
        metre = cams.f[c] / max(z[0], 0.1)                 # pixels per metre at the wrist
        gate = max(0.5 * np.linalg.norm(pw - pe), 0.09 * metre)
        best = None
        for sl, *_ in HANDS.values():
            if fr.conf[c, sl].max() <= 0:
                continue
            uv = fr.uv[c, sl]
            dist = np.linalg.norm(uv[0] - pw)
            size = np.linalg.norm(uv - uv[0], axis=1).max()
            if (dist < gate and dist <= np.linalg.norm(uv[0] - po) + 1e-6
                    and 0.03 * metre < size < 0.3 * metre and (best is None or dist < best[0])):
                best = (dist, uv, fr.world[c, sl] * scale)
        if best:
            shape = (best[2] - best[2].mean(0)) @ cams.R[c]          # camera -> world axes
            views.append((c, best[1], shape, None, 1.0))
    return views


def face_views(cams, fr, body, records, ids):
    """cameras that see the face, weighted by how frontal their view is"""
    views = []
    if not np.isfinite(body[[0, 7, 8]]).all():
        return views
    forward = body[0] - body[[7, 8]].mean(0)
    forward /= max(np.linalg.norm(forward), 1e-9)
    nose = ids.index(NOSE_TIP)
    for c in range(len(cams.names)):
        i = fr.index[c]
        lm = records[c][i].get("face_landmarks") if i >= 0 else None
        if not lm:
            continue
        to_cam = cams.center(c) - body[0]
        frontal = float(forward @ to_cam / max(np.linalg.norm(to_cam), 1e-9))
        if frontal < 0.1:
            continue
        P = np.array([[lm[j]["x"], lm[j]["y"], lm[j]["z"]] for j in ids])
        uv = P[:, :2] * (cams.W[c], cams.H[c])
        (pn,), z = cams.project(c, body[[0]])
        metre = cams.f[c] / max(z[0], 0.1)
        size = np.linalg.norm(np.ptp(uv, axis=0))
        if np.linalg.norm(uv[nose] - pn) > 0.06 * metre or not 0.08 * metre < size < 0.45 * metre:
            continue
        # MediaPipe face z has the same scale as x (image widths); weak perspective
        cam3d = np.c_[uv, P[:, 2] * cams.W[c]] / metre
        views.append((c, uv, (cam3d - cam3d.mean(0)) @ cams.R[c], None, frontal ** 2))
    return views


# ---------------------------------------------------------------- export
def _runs(present, stamps, shortest):
    have = np.flatnonzero(present)
    if not len(have):
        return []
    dt = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 1000 / 30
    return [r for r in np.split(have, np.flatnonzero(np.diff(stamps[have]) > 1.5 * dt) + 1)
            if len(r) >= shortest]


def follow_motion(raw, calm, runs, threshold=2.0, cap_m=0.008, floor_m=0.0):
    """(T,N,3): `calm` (smoothed) where `raw` is within its usual noise of it,
    `raw` where the two differ by clearly more, blended in between. The N points
    decide together. `cap_m` stops a clip that moves all the time from being
    mistaken for a noisy one."""
    if not runs:
        return calm
    done = np.concatenate(runs)
    detail = np.zeros_like(raw)
    for r in runs:
        med = median_filter(raw[r], size=(5, 1, 1), mode="nearest")
        dev = np.linalg.norm(raw[r] - med, axis=2)
        usual = median_filter(dev, size=(9, 1), mode="nearest")
        spike = dev > np.maximum(4 * usual, 1.5 * cap_m)          # one frame outliers
        detail[r] = np.where(spike[..., None], med, raw[r]) - calm[r]
    level = np.zeros(len(raw))
    for r in runs:
        power = np.sum(detail[r] ** 2, axis=2)                    # the liveliest quarter
        power = np.sort(power, axis=1)[:, -max(1, raw.shape[1] // 4):].mean(1)
        level[r] = np.sqrt(uniform_filter1d(power, 3, mode="nearest"))
    noise = max(threshold * min(np.percentile(level[done], 40), cap_m), floor_m, 1e-9)
    w = level ** 4 / (level ** 4 + noise ** 4)
    out = calm.copy()
    out[done] += (w[:, None, None] * detail)[done]
    return out


def lively_arms(raw, smoothed, stamps, floor_m=0.015):
    """the pipeline's smoothing removes shakes faster than a few per second from
    the arms; give elbows, wrists and hand points their motion back where it is
    more than `floor_m` off the smoothed path (and above the usual jitter)"""
    out = smoothed.copy()
    for joints in ARMS:
        ok = np.isfinite(raw[:, joints]).all((1, 2)) & np.isfinite(smoothed[:, joints]).all((1, 2))
        out[:, joints] = follow_motion(raw[:, joints], smoothed[:, joints], _runs(ok, stamps, 5),
                                       floor_m=floor_m)
    return out


def smooth_face(X, stamps, parts, window=5, threshold=3.0):
    """head movement and facial expression are handled separately

    A face is first split into where the head is and how it is turned, and the
    shape left once that is removed. The head gets the body's smoothing. The
    person's own proportions come from that shape as observed. Its changes over
    time are filtered according to how each part can move (`parts`: point ids):

    nose, outline   cannot move suddenly: median over 9 frames, then a wide filter
    brows           the same, with a narrower filter
    lips            smoothed, but followed where they move by more than
                    `threshold` times their usual noise
    eyes            eyelids and irises move too briefly to tell from noise, so
                    they are only lightly filtered
    """
    runs = _runs(np.isfinite(X[:, 0, 0]), stamps, window)
    out = X.copy()
    if not runs or window < 2:
        return out
    done = np.concatenate(runs)
    per_frame = (1000 / 30) / float(np.median(np.diff(stamps)))
    centre = X.mean(axis=1, keepdims=True)
    shape = X - centre
    mean = np.median(shape[done], axis=0)
    # the head's rotation is read from the points that expressions do not move
    still = parts["nose"] + parts["outline"] + parts["brows"]
    still = still or list(range(X.shape[1]))
    for _ in range(3):
        R = np.tile(np.eye(3), (len(X), 1, 1))
        base = mean[still] - mean[still].mean(0)
        seen = shape[done][:, still]
        R[done] = _kabsch(np.broadcast_to(base, seen.shape), seen - seen.mean(1, keepdims=True))
        local = shape @ R                                # expression, head turn removed
        mean = np.median(local[done], axis=0)
        mean -= mean.mean(0)
    calm = tmp.smooth(local, runs, window)
    result = calm.copy()
    for names, median, sigma in ((("nose", "outline"), 9, 3.0), (("brows",), 7, 2.0)):
        g = [i for name in names for i in parts[name]]
        for r in runs if g else []:
            x = median_filter(local[np.ix_(r, g)], size=(median, 1, 1), mode="nearest")
            result[np.ix_(r, g)] = gaussian_filter1d(x, sigma * per_frame, axis=0, mode="nearest")
    if parts["lips"]:
        g = parts["lips"]
        result[:, g] = follow_motion(local[:, g], calm[:, g], runs, threshold, cap_m=0.0015)
    if parts["eyes"]:
        g = parts["eyes"]
        for r in runs:
            result[np.ix_(r, g)] = gaussian_filter1d(local[np.ix_(r, g)], 1.0 * per_frame,
                                                     axis=0, mode="nearest")
    turn = tmp.smooth(R, runs, window)
    turn = np.where(np.isfinite(turn), turn, np.eye(3))
    place = tmp.smooth(centre, runs, window)
    for r in runs:
        turn[r] = gaussian_filter1d(turn[r], 1.0 * per_frame, axis=0, mode="nearest")
    U, _, Vt = np.linalg.svd(turn)
    out[done] = (place + result @ np.swapaxes(U @ Vt, 1, 2))[done]
    return out


def camera_meshes(cam):
    """rectangular based pyramid: apex at the camera centre, base along its view"""
    R = np.array(cam["R_world_to_cam"])
    C = np.array(cam["position_m"])
    h = FRUSTUM_DEPTH_M * cam["height"] / 2 / cam["fy"]
    w = FRUSTUM_DEPTH_M * cam["width"] / 2 / cam["fx"]
    corners = [(-w, -h), (w, -h), (w, h), (-w, h)]             # image TL, TR, BR, BL
    verts = [C] + [C + R.T @ np.array([x, y, FRUSTUM_DEPTH_M]) for x, y in corners]
    return {"vertices": [v.tolist() for v in verts],
            "vertex_names": ["apex", "top_left", "top_right", "bottom_right", "bottom_left"],
            "triangles": [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 3, 2], [1, 4, 3]],
            "edges": [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]}


def export_skeleton(path, inputs, records, frames, cams, body, scene, scale, hand_edges, window=5,
                    log=lambda msg: None, hand_smoothing=1.0, face_threshold=3.0, raw_body=None, arm_shake_m=0.015):
    """body: (frames,33,3) smoothed joints in final world metres. `records`: raw
    input records per camera. `scale`: factor the pipeline applied to metres."""
    source = json.loads(inputs[0].read_text()).get("metadata", {}) \
        if inputs[0].suffix == ".json" else {}
    contours = source.get("contours", {})
    face_contours = contours.get("face", {})
    ids = sorted({i for loop in face_contours.values() for i in loop} | {NOSE_TIP}) \
        if face_contours else list(range(478))

    stamps = np.array([f.timestamp_ms for f in frames], float)
    F = len(frames)
    if raw_body is not None:
        body = lively_arms(raw_body, body, stamps, arm_shake_m)
    parts, seen_by = {}, {}
    for side, (sl, wrist, _) in HANDS.items():
        # bone lengths of this person's hand, from all detections
        W = np.concatenate([f.world[c, sl][None] for f in frames for c in range(len(cams.names))
                            if f.conf[c, sl].max() > 0] or [np.zeros((0, 21, 3))]) * scale
        bones = [((a, b), float(np.median(np.linalg.norm(W[:, a] - W[:, b], axis=1))))
                 for a, b in hand_edges] if len(W) else []
        seen = []
        for k, fr in enumerate(frames):
            seen.append(hand_views(cams, fr, body[k], side, scale))
        # MediaPipe's own hand size is a generic guess. Fit, measure this person's
        # bones from the result, resize its 3D shapes to match, and fit again.
        for turn in range(3):
            log(f"{side} hand: per frame fit, pass {turn + 1} of 3")
            X = np.full((F, 21, 3), np.nan)
            used = [[] for _ in range(F)]
            kept = [[] for _ in range(F)]
            for k in range(F):
                if not seen[k]:
                    continue
                got, used[k] = fit_reliable(cams, seen[k], 14.0, 35.0, anchor_index=0,
                                            anchor=body[k][wrist], bones=bones,
                                            sigma_shape=0.02, sigma_px=5.0)
                if got is not None:
                    X[k] = got
                    kept[k] = [v for v in seen[k] if v[0] in used[k]]
            have = np.flatnonzero(np.isfinite(X[:, 0, 0]))
            if turn == 2 or not len(have) or not bones:
                break
            measured = [((a, b), float(np.median(np.linalg.norm(X[have, a] - X[have, b], axis=1))))
                        for (a, b), _ in bones]
            ratio = float(np.median([new / max(old, 1e-6)
                                     for (_, new), (_, old) in zip(measured, bones)]))
            bones = measured
            seen = [[(c, uv, shape * ratio, extra, w) for c, uv, shape, extra, w in views]
                    for views in seen]
        have = np.flatnonzero(np.isfinite(X[:, 0, 0]))
        if len(have) and bones:
            log(f"{side} hand: anatomical fit over time")
            hand = Hand(X[have], dict(bones), side)
            dt = float(np.median(np.diff(stamps))) if F > 1 else 1000 / 30
            for run in np.split(have, np.flatnonzero(np.diff(stamps[have]) > 1.5 * dt) + 1):
                X[run] = fit_sequence(cams, hand, X[run], [kept[k] for k in run],
                                      body[run, wrist], dt, hand_smoothing)
        parts[f"{side}_hand"], seen_by[f"{side}_hand"] = X, used

    X = np.full((F, len(ids), 3), np.nan)
    used = [[] for _ in range(F)]
    for k, fr in enumerate(frames):
        if k % 20 == 0:
            log(f"face {k}/{F}")
        views = face_views(cams, fr, body[k], records, ids)
        if views:
            got, used[k] = fit_reliable(cams, views, 8.0, 30.0, anchor_index=ids.index(NOSE_TIP),
                                        anchor=body[k][0], sigma_shape=0.004,
                                        sigma_anchor=0.05, sigma_px=4.0,
                                        sigma_offset=4.0)
            if got is not None:
                X[k] = got
    keys = {"eyes": ("eyelid", "iris"), "brows": ("eyebrow",), "lips": ("lip",),
            "nose": ("nose", "nostril")}
    face_parts, taken = {}, set()
    for part, words in keys.items():
        face_parts[part] = sorted({new_id for new_id, i in enumerate(ids)
                                   for name, loop in face_contours.items()
                                   if i in loop and any(w in name.lower() for w in words)} - taken)
        taken |= set(face_parts[part])
    face_parts["outline"] = [j for j in range(len(ids)) if j not in taken]
    parts["face"] = smooth_face(X, stamps, face_parts, window, face_threshold)
    seen_by["face"] = used

    def point(p, extra=None):
        out = {k: round(float(v), 5) for k, v in zip("xyz", p)}
        return {**out, **extra} if extra else out

    def part(P):
        return [point(p) for p in P] if np.isfinite(P).all() else []

    def pose(k, fr):
        """pose landmarks with visibility/presence: mean of the two best cameras"""
        raw = [records[c][i]["pose_landmarks"] for c, i in enumerate(fr.index)
               if i >= 0 and records[c][i].get("pose_landmarks")]
        scores = {key: np.sort([[q.get(key, 1.0) for q in lm] for lm in raw], axis=0)[-2:].mean(0)
                  for key in ("visibility", "presence")} if raw else {}
        return [point(p, {key: round(float(v[j]), 5) for key, v in scores.items()})
                if np.isfinite(p).all() else None for j, p in enumerate(body[k])]

    out_frames = []
    for k, fr in enumerate(frames):
        P = pose(k, fr)
        out_frames.append({
            "timestamp_ms": round(float(fr.timestamp_ms), 3),
            "right_hand_world_landmarks": part(parts["right_hand"][k]),
            "left_hand_world_landmarks": part(parts["left_hand"][k]),
            "pose_world_landmarks": P if all(P) else [],
            "face_world_landmarks": part(parts["face"][k]),
        })

    new = {old: i for i, old in enumerate(ids)}
    cameras = []
    for cam in scene["cameras"]:
        R = np.array(cam["R_world_to_cam"])
        cameras.append({
            **{k: cam[k] for k in ("name", "width", "height", "fx", "fy", "cx", "cy",
                                   "fov_x_deg", "fov_y_deg", "azimuth_deg", "elevation_deg",
                                   "roll_deg", "position_m", "R_world_to_cam", "t_world_to_cam")},
            "forward": R[2].tolist(), "right": R[0].tolist(), "up": (-R[1]).tolist(),
            "K": [[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]],
            "time_offset_ms": scene["preprocessing"][cam["name"]]["time_offset_ms"],
            "mesh": camera_meshes(cam)})
    metadata = {
        "description": scene_name(inputs[0].absolute()).replace("\\", "/").split("/")[-1],
        **{k: source[k] for k in ("model", "model_url") if k in source},
        "coordinate_system": {
            "units": "metres", "up": "+Y", "origin": "median hip position over the clip",
            "forward": "+Z towards the reference camera", "handedness": "right",
            "reference_camera": scene["reference_camera"],
            "note": "one world frame for all landmarks and cameras (not hip centred per frame)",
            "camera_model": "OpenCV: x_cam = R_world_to_cam @ X_world + t_world_to_cam; "
                            "pixel = K @ (x_cam / x_cam.z)"},
        "person_height_m": round(scene["height"]["estimated_standing_m"], 3),
        "floor_y_m": scene["floor_y_m"],
        "vertices": {**source.get("vertices", {}), "face": ids},
        "contours": {**contours, **({"face": {k: [new[i] for i in v] for k, v in face_contours.items()}}
                                    if face_contours else {})},
        "cameras": cameras,
        "skipped_timestamps_ms": scene["skipped_timestamps_ms"],
    }
    path.write_text(json.dumps({"metadata": metadata, "frames": out_frames},
                               separators=(",", ":"), allow_nan=False)
                            .replace('},"cameras":[', '},\n"cameras":[\n')
                            .replace('},{"name":"', '},\n{"name":"')
                            .replace('},"frames":[', '},\n"frames":[\n')
                            .replace('},{"timestamp_ms":', '},\n{"timestamp_ms":'))
    return {name: int(sum(bool(f[f"{name}_world_landmarks"]) for f in out_frames))
            for name in ("pose", "left_hand", "right_hand", "face")}
