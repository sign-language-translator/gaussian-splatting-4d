#!/usr/bin/env python3
"""
Visualise mp4dgs outputs. Reads ONLY the serialized files (scene.json,
frames/*.json, frames/*.npz); never imports the estimator.

  python mp4dgs_viz.py out                 # frame 0 + temporal plots
  python mp4dgs_viz.py out --frame 12
Writes to out/viz/:
  viewer.html     interactive: scrub / play through timestamps; cameras, hull,
                  body parts, skeleton; "view from" each camera
  overlays.png    per camera: mask + observed (green) vs reprojected (red) joints
  parts.png       2D Voronoi split of each mask
  renders.png     coloured points reprojected into each camera
  topdown.png     camera rig seen from above and from the side
  temporal.png    noise over time (>= 3 frames)
  noise.png       per landmark jitter, learned reliability, camera spread
"""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mp4dgs_viewer

EDGES = [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (15, 19), (16, 20), (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32),
         (0, 7), (0, 8)]


def arr(x):
    return np.array(x, dtype=float)        # JSON null -> NaN


def load(out, i):
    scene = json.loads((out / "scene.json").read_text())
    path = out / scene["frames"][i]
    rec = json.loads(path.read_text())
    npz = None
    if "hull" in rec["estimates"]:
        npz = np.load(path.with_suffix(".npz"))
    return scene, rec, npz


def mask_of(npz, name, W, H):
    key = f"mask_{name}"
    if key not in npz:
        return None
    return np.unpackbits(npz[key])[:W * H].reshape(H, W).astype(bool)


def project(cam, P):
    Xc = P @ arr(cam["R_world_to_cam"]).T + arr(cam["t_world_to_cam"])
    return Xc[:, :2] / Xc[:, 2:] * (cam["fx"], cam["fy"]) + (cam["cx"], cam["cy"]), Xc[:, 2]


def skeleton(ax, uv, color, alpha=1.0):
    for a, b in EDGES:
        ax.plot(uv[[a, b], 0], uv[[a, b], 1], color=color, lw=1, alpha=alpha)
    ax.scatter(uv[:33, 0], uv[:33, 1], s=8, c=color, alpha=alpha)
    for sl in (slice(33, 54), slice(54, 75)):
        ax.scatter(uv[sl, 0], uv[sl, 1], s=2, c=color, alpha=alpha)


def per_camera_figures(out, scene, est, npz):
    cams = scene["cameras"]
    figs = {k: plt.subplots(1, len(cams), figsize=(3.6 * len(cams), 6.6), squeeze=False)
            for k in ("overlays", "parts", "renders")}
    cmap = plt.get_cmap("tab20")
    for i, cam in enumerate(cams):
        n = cam["name"]
        W, H = cam["width"], cam["height"]
        axes = {k: f[1][0][i] for k, f in figs.items()}
        for ax in axes.values():
            ax.set(xlim=(0, W), ylim=(H, 0), aspect="equal", title=n)
            ax.axis("off")
        m = mask_of(npz, n, W, H)
        if m is None:
            continue
        thumb = npz[f"thumb_{n}"] if f"thumb_{n}" in npz else (m * 120).astype(np.uint8)
        axes["overlays"].imshow(thumb, extent=(0, W, H, 0), cmap="gray")
        obs, conf = arr(est["observed_2d_px"][n]), arr(est["observed_confidence"][n])
        obs[conf <= 0.05] = np.nan
        skeleton(axes["overlays"], obs, "lime")
        skeleton(axes["overlays"], arr(est["projected_2d_px"][n]), "red", 0.8)
        err = arr(est["reprojection_error_px"][n])[:33]
        if np.isfinite(err).any():
            axes["overlays"].set_title(f"{n}: median {np.nanmedian(err):.0f}px")

        lab = npz[f"parts2d_{n}"]
        rgb = cmap(np.maximum(lab.astype(int) - 1, 0) % 20)[..., :3]
        rgb[lab == 0] = 0
        axes["parts"].imshow(rgb, extent=(0, W, H, 0), interpolation="nearest")

        P, col = npz["points"], npz["colors"]
        uv, z = project(cam, P)
        order = np.argsort(-z)
        axes["renders"].set_facecolor("black")
        axes["renders"].imshow((m * 45).astype(np.uint8), cmap="gray", vmin=0, vmax=255,
                               extent=(0, W, H, 0))
        axes["renders"].scatter(uv[order, 0], uv[order, 1], c=col[order] / 255, s=1.5, linewidths=0)
        sil = est["hull"]["silhouette_agreement"].get(n)
        if sil:
            axes["renders"].set_title(f"{n}: IoU {sil['iou']:.2f}")
    for k, (fig, _) in figs.items():
        fig.tight_layout()
        fig.savefig(out / "viz" / f"{k}.png", dpi=110)
        plt.close(fig)


def rig_figure(out, scene, est):
    J = arr(est["joints_world_m"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (i, j, title, xl, yl) in zip(axes, [(0, 2, "top view", "x (m)", "z (m)"),
                                                (2, 1, "side view", "z (m)", "y up (m)")]):
        for a, b in EDGES:
            ax.plot(J[[a, b], i], J[[a, b], j], "k", lw=1)
        for cam in scene["cameras"]:
            C, fwd = arr(cam["position_m"]), arr(cam["R_world_to_cam"])[2]
            ax.scatter(C[i], C[j], s=40)
            ax.annotate(f"{cam['name']}\naz {cam['azimuth_deg']:.0f} el {cam['elevation_deg']:.0f}",
                        (C[i], C[j]), fontsize=8)
            ax.arrow(C[i], C[j], 0.4 * fwd[i], 0.4 * fwd[j], head_width=0.05, color="gray")
        if j == 1:
            ax.axhline(scene["floor_y_m"], color="brown", ls="--", lw=1)
        ax.set(title=title, xlabel=xl, ylabel=yl)
        ax.axis("equal")
    axes[0].invert_yaxis()              # reference camera at the bottom
    fig.tight_layout()
    fig.savefig(out / "viz" / "topdown.png", dpi=110)
    plt.close(fig)


def temporal_figure(out, scene):
    if len(scene["frames"]) < 3:
        return
    recs = [json.loads((out / f).read_text()) for f in scene["frames"]]
    t = np.array([r["timestamp_ms"] for r in recs]) / 1000
    X = np.stack([arr(r["estimates"]["joints_world_m"]) for r in recs])
    fig, ax = plt.subplots(5, 1, figsize=(12, 15), sharex=True)
    for c in scene["cameras"]:
        e = np.stack([arr(r["estimates"]["reprojection_error_px"][c["name"]])[:33] for r in recs])
        with np.errstate(all="ignore"):
            ax[0].plot(t, np.nanmedian(e, axis=1), label=c["name"], lw=1)
        obs = np.stack([arr(r["estimates"]["observed_2d_px"][c["name"]]) for r in recs])
        conf = np.stack([arr(r["estimates"]["observed_confidence"][c["name"]]) for r in recs])
        sw = obs[:, 11, 0] - obs[:, 12, 0]
        sw[conf[:, 11] <= 0.05] = np.nan
        ax[1].plot(t, sw, lw=1, label=c["name"])
    ax[0].set(ylabel="median reproj. error (px)", yscale="log")
    ax[1].set(ylabel="signed shoulder width (px)\n(collapse / flip artefacts)")
    for a, b in [(11, 12), (23, 24), (11, 13), (13, 15), (23, 25)]:
        ax[2].plot(t, np.linalg.norm(X[:, a] - X[:, b], axis=1), lw=1,
                   label=f"{scene['joint_names_pose'][a]}-{scene['joint_names_pose'][b]}")
    ax[2].set(ylabel="bone length (m)")
    for j in (0, 11, 15, 16, 23, 25):
        ax[3].plot(t, np.linalg.norm(X[:, j] - np.nanmedian(X[:, j], axis=0), axis=1), lw=1,
                   label=scene["joint_names_pose"][j])
    ax[3].set(ylabel="distance from median\nposition (m)")
    vol = [r["estimates"].get("hull", {}).get("volume_m3", np.nan) for r in recs]
    keep = np.isfinite(vol)
    ax[4].plot(t[keep], np.array(vol)[keep], marker=".")
    ax[4].set(ylabel="hull volume (m³)", xlabel="time (s)")
    for a in ax[:4]:
        a.legend(fontsize=8, ncol=6)
    fig.tight_layout()
    fig.savefig(out / "viz" / "temporal.png", dpi=100)
    plt.close(fig)


def noise_figure(out, scene):
    stats = scene["statistics"]
    if "landmark_jitter_px" not in stats:
        return
    names = scene["joint_names_pose"]
    fig, ax = plt.subplots(3, 1, figsize=(13, 11))
    x = np.arange(33)
    for k, cam in enumerate(scene["cameras"]):
        n = cam["name"]
        ax[0].bar(x + 0.2 * k, [stats["landmark_jitter_px"][n][j] or 0 for j in names], 0.2, label=n)
        ax[1].bar(x + 0.2 * k, [scene["learned_reliability"][n][j] for j in names], 0.2, label=n)
    for a, title in zip(ax[:2], ("2D jitter (px)", "learned reliability (1 = trusted)")):
        a.set_xticks(x + 0.3, names, rotation=90, fontsize=7)
        a.set_ylabel(title)
        a.legend(fontsize=8, ncol=4)
    over = stats.get("camera_over_time")
    if over:
        for n, v in over["cameras"].items():
            ax[2].plot(v["per_window_rotation_from_mean_deg"], marker="o", label=n)
        ax[2].set(xlabel="time window", ylabel="camera rotation\nfrom mean (deg)")
        ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "viz" / "noise.png", dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--frame", type=int, default=0, help="frame for the static PNG figures")
    ap.add_argument("--max-points", type=int, default=100_000, help="points per frame in viewer.html")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", "All-NaN", RuntimeWarning)
    out = Path(a.out)
    (out / "viz").mkdir(exist_ok=True)
    scene, rec, npz = load(out, a.frame)
    rig_figure(out, scene, rec["estimates"])
    if scene.get("diagnostics"):
        if npz is not None:
            per_camera_figures(out, scene, rec["estimates"], npz)
        temporal_figure(out, scene)
        noise_figure(out, scene)
    else:
        print("overlay, part, noise and temporal figures need mp4dgs.py --diagnostics")
    mp4dgs_viewer.build(out, scene, a.max_points)
    print("wrote", out / "viz")


if __name__ == "__main__":
    main()
