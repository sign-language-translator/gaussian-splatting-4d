#!/usr/bin/env python3
"""Ground-truth check: render a capsule body from 4 known cameras, fake the
MediaPipe outputs (with noise, depth error and glitches), run the pipeline and
compare.  python tests/test_synthetic.py [n_frames] [seed] [mixed]"""
import json, sys, tempfile
from pathlib import Path
import cv2, numpy as np
from pycocotools import mask as M
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mp4dgs as m

W, H, F = 1080, 1920, 1650.0

def skeleton(phase):
    """seated person, y up, facing +z; arms move with phase"""
    J = np.zeros((33, 3))
    def put(i, x, y, z): J[i] = (x, y, z)
    put(0, 0, .68, .13)
    for i, (x, y) in {1:(.02,.71), 2:(.035,.71), 3:(.05,.71), 4:(-.02,.71), 5:(-.035,.71), 6:(-.05,.71)}.items():
        put(i, x, y, .11)
    put(7, .08, .69, .02); put(8, -.08, .69, .02); put(9, .03, .63, .11); put(10, -.03, .63, .11)
    for side, l in ((1, 0), (-1, 1)):
        sh = np.array([.19 * side, .50, 0.]); J[11 + l] = sh
        a = 0.5 + 0.9 * np.sin(phase + 2 * l); b = 1.2 + 0.8 * np.cos(1.7 * phase + l)
        el = sh + .29 * np.array([side * .35, -np.cos(a), np.sin(a)]) / np.linalg.norm([.35, 1])
        wr = el + .26 * np.array([-side * .2, -np.cos(b), np.sin(b)]) / np.linalg.norm([.2, 1])
        J[13 + l], J[15 + l] = el, wr
        d = (wr - el) / np.linalg.norm(wr - el)
        for k, off in ((17, .03 * side), (19, .0), (21, -.03 * side)):
            J[k + l] = wr + .08 * d + (off, 0, 0)
        put(23 + l, .11 * side, 0, 0); put(25 + l, .14 * side, -.02, .42)
        put(27 + l, .15 * side, -.45, .40); put(29 + l, .15 * side, -.51, .36)
        put(31 + l, .17 * side, -.51, .55)
    return J

def look_at(pos, target, roll):
    z = target - pos; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    R = Rotation.from_euler("z", roll, degrees=True).as_matrix() @ R
    return R, -R @ pos

def rig():
    cams = []
    for az, el, d, roll in ((0, 5, 2.3, 2), (8, -28, 2.0, -3), (42, -8, 2.1, 4), (-48, 32, 2.3, -5)):
        a, e = np.radians([az, el])
        pos = d * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]) + (0, .1, 0)
        cams.append(look_at(pos, np.array([0, .08, .1]), roll))
    return cams

def proj(cam, P, spec=None):
    W_, H_, F_ = spec[:3] if spec else (W, H, F)
    R, t = cam
    Pc = P @ R.T + t
    return Pc[:, :2] / Pc[:, 2:] * F_ + (W_ / 2, H_ / 2), Pc[:, 2]

def render_mask(cam, J, spec=None):
    W_, H_, F_ = spec[:3] if spec else (W, H, F)
    img = np.zeros((H_, W_), np.uint8)
    for _, a, b, r in m.BONES:
        P = m.joint_pos(J, a) + np.linspace(0, 1, 30)[:, None] * (m.joint_pos(J, b) - m.joint_pos(J, a))
        uv, z = proj(cam, P, spec)
        for (u, v), d in zip(uv, z):
            cv2.circle(img, (int(u), int(v)), int(F_ * r / d), 1, -1)
    return img

# per camera (width, height, focal, fps, clock offset ms) for the mixed test
MIXED = [(1080, 1920, 1650., 30.0, 0), (720, 1280, 1100., 30.25, 70),
         (1440, 2560, 2200., 29.92, -55), (1920, 1080, 1650., 25.0, 40)]
PLAIN = [(W, H, F, 30.0, 0)] * 4


def fake(n_frames, seed=0, mixed=False):
    """4 camera recordings of the same motion. `mixed` gives each camera its own
    resolution, frame rate and clock offset, and removes a stretch of frames."""
    rng = np.random.default_rng(seed)
    cams, out = rig(), [[] for _ in range(4)]
    specs = MIXED if mixed else PLAIN
    bias = rng.normal(0, 5, (4, 33, 2))            # per view systematic landmark error
    duration = n_frames / 30
    for c, cam in enumerate(cams):
        w, h, f, fps, off = specs[c]
        px = max(w, h) / 1920
        for i in range(int(duration * fps) if mixed else n_frames):
            t = i / fps
            J = skeleton((t + off / 1000) * 30 * 0.12 if mixed else i * 0.37)
            uv = proj(cam, J, specs[c])[0] + (bias[c] + rng.normal(0, 4, (33, 2))) * px
            if n_frames > 10 and c == 2 and i % 11 == 5:       # width collapse artefact
                uv[:, 0] = uv[:, 0].mean() + (uv[:, 0] - uv[:, 0].mean()) * 0.02
            world = (J - (J[23] + J[24]) / 2) @ cam[0].T
            world = world * (1, 1, rng.uniform(.75, 1.2)) + rng.normal(0, .02, (33, 3))
            rle = M.encode(np.asfortranarray(render_mask(cam, J, specs[c])))
            lm = lambda A: [dict(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=.97, presence=.99) for p in A]
            rec = dict(timestamp_ms=1000 / fps * i, face_landmarks=[],
                pose_landmarks=lm(np.c_[uv / (w, h), np.zeros(33)]), pose_world_landmarks=lm(world),
                left_hand_landmarks=[], right_hand_landmarks=[],
                segmentation_mask=dict(size=[h, w], counts=rle["counts"].decode()))
            if mixed and c == 3 and n_frames // 3 <= i < n_frames // 3 + 12:   # long dropout
                rec.update(pose_landmarks=[], pose_world_landmarks=[], segmentation_mask=None)
            if mixed and c in (1, 2) and n_frames // 2 <= i < n_frames // 2 + 14:  # frames lost
                continue
            out[c].append(rec)
    return cams, out

def main(n_frames=1, sil=None, seed=0, mixed=False):
    cams, data = fake(n_frames, seed, mixed)
    specs = MIXED if mixed else PLAIN
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for c in range(4):
            paths.append(f"{d}/cam{c}.json")
            w, h = specs[c][:2]
            Path(paths[-1]).write_text(json.dumps(
                {"metadata": {"size": {"width": w, "height": h}}, "frames": data[c]}))
        kw = {} if sil is None else {"silhouette_sigma": sil}
        # mixed: the clock offsets are larger than real rigs, so widen the search
        if mixed:
            kw.update(per_camera_focal=False, max_offset_frames=5)
        scene = m.run(paths, f"{d}/out", cfg=m.Config(**kw), hull_every=max(1, n_frames))
        J = np.array(json.load(open(f"{d}/out/frames/frame_000000.json"))["estimates"]["joints_world_m"], float)[:33]
    rot = []
    est = scene["cameras"]
    for c in range(1, 4):
        Re = np.array(est[c]["R_world_to_cam"]) @ np.array(est[0]["R_world_to_cam"]).T
        Rg = cams[c][0] @ cams[0][0].T
        rot.append(np.degrees(Rotation.from_matrix(Re @ Rg.T).magnitude()))
    res = dict(rotation_err_deg=np.round(rot, 1).tolist(),
               focal_err_pct=[round(100 * (e["fx"] / s[2] - 1), 1) for e, s in zip(est, specs)],
               elev_err_deg=[round(float(est[c]["elevation_deg"] - np.degrees(np.arcsin(
                   (-cams[c][0].T @ cams[c][1])[1] / np.linalg.norm(-cams[c][0].T @ cams[c][1])))), 1)
                   for c in range(4)],
               bone_scale=round(float(np.linalg.norm(J[11] - J[12]) / .38), 3),
               offsets_ms=[scene["preprocessing"][f"cam{c}"]["time_offset_ms"] for c in range(4)],
               true_offsets_ms=[-s[4] for s in specs],
               skipped=len(scene["skipped_timestamps_ms"]),
               flagged=len(scene["statistics"]["flagged_frames"]), up=scene["up_source"])
    print(f"RESULT frames={n_frames} seed={seed} mixed={mixed}", res)

if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 1, None, int(a[1]) if len(a) > 1 else 0, "mixed" in a)
