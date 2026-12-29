#!/usr/bin/env python
"""Visualize MediaPipe holistic landmark JSON files as GIFs.

Produces (per input JSON):
  <stem>_image-landmarks.gif     2D landmarks drawn over a canvas (+ segmentation mask as alpha)
  <stem>_world3d-landmarks.gif   3D world landmarks animation (pose + both hands)
  <stem>_face_blendshapes.gif    face blendshape bar chart over time (off by default)
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import PIL.ImageChops
import PIL.ImageSequence
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers.category import Category
from mediapipe.tasks.python.components.containers.landmark import Landmark, NormalizedLandmark
from mediapipe.tasks.python.vision import drawing_styles, drawing_utils
from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarkerResult
from pycocotools import mask as mu

NOSE_CONTOURS = {
    "nose_bridge": [168, 6, 197, 195, 5, 4, 1, 19, 94, 2],
    "nose_width": [294, 278, 344, 440, 275, 4, 45, 220, 115, 48, 64],
    "left_nostril": [60, 75, 59, 166, 79, 239, 238, 20],
    "right_nostril": [290, 305, 289, 392, 309, 459, 458, 250],
}

NOSE_CONNECTIONS = []
NOSE_CONNECTIONS_SPEC = {}
for _i, _path in enumerate(NOSE_CONTOURS.values()):
    for _s, _e in zip(_path, _path[1:]):
        NOSE_CONNECTIONS.append(vision.FaceLandmarksConnections.Connection(_s, _e))
        NOSE_CONNECTIONS_SPEC[(_s, _e)] = drawing_utils.DrawingSpec(color=(220 - _i * 40, (_i + 1) * 60, 0))


# ---------------------------------------------------------------- loading

def decode_rle(rle: dict):
    return mu.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})


def deserialize_mp_results(loaded: dict):
    """Rebuild (HolisticLandmarkerResult, timestamp_ms) tuples from the loaded JSON."""
    frames = []
    for frame in loaded["frames"]:
        result = HolisticLandmarkerResult(**{
            k: [
                Category(**x) if k == "face_blendshapes"
                else Landmark(**x) if "_world_" in k
                else NormalizedLandmark(x=x["x"], y=x["y"], z=x["z"])
                for x in v
            ]
            for k, v in frame.items()
            if k not in ("timestamp_ms", "segmentation_mask")
        })
        result.segmentation_mask = decode_rle(frame["segmentation_mask"]) if "segmentation_mask" in frame else None
        frames.append((result, frame["timestamp_ms"]))
    return frames


def frame_duration_ms(loaded: dict, default=40):
    ts = [f["timestamp_ms"] for f in loaded["frames"]]
    if len(ts) < 2:
        return default
    return max(1, int(round(float(np.median(np.diff(ts))))))


# ---------------------------------------------------------------- helpers

def autocrop_frames(frames, background=(255, 255, 255)):
    """Crop all frames to the union bounding box of non-background pixels."""
    bbox = None
    for frame in frames:
        rgb = frame.convert("RGB")
        diff = PIL.ImageChops.difference(rgb, PIL.Image.new("RGB", rgb.size, background))
        b = diff.getbbox()
        if b is None:
            continue
        bbox = b if bbox is None else (
            min(bbox[0], b[0]), min(bbox[1], b[1]), max(bbox[2], b[2]), max(bbox[3], b[3])
        )
    if bbox is None:
        return frames
    return [f.crop(bbox) for f in frames]


def draw_landmarks_on_image(rgb_image, detection_result, mesh=True):
    annotated = np.copy(rgb_image[:, :, :3] if rgb_image.shape[2] == 4 else rgb_image)

    if detection_result.pose_landmarks:
        drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=detection_result.pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
            connection_drawing_spec=drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2),
        )

    face = detection_result.face_landmarks
    if face:
        face_layers = []
        if mesh:
            face_layers.append((vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                                drawing_styles.get_default_face_mesh_tesselation_style()))
        face_layers += [
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
             drawing_styles.get_default_face_mesh_contours_style()),
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
             drawing_styles.get_default_face_mesh_iris_connections_style()),
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
             drawing_styles.get_default_face_mesh_iris_connections_style()),
            (NOSE_CONNECTIONS, NOSE_CONNECTIONS_SPEC),
        ]
        for connections, spec in face_layers:
            drawing_utils.draw_landmarks(
                image=annotated,
                landmark_list=face,
                connections=connections,
                landmark_drawing_spec=None,
                connection_drawing_spec=spec,
            )

    for hand in (detection_result.left_hand_landmarks, detection_result.right_hand_landmarks):
        if hand:
            drawing_utils.draw_landmarks(
                image=annotated,
                landmark_list=hand,
                connections=vision.HandLandmarksConnections.HAND_CONNECTIONS,
                landmark_drawing_spec=drawing_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec=drawing_styles.get_default_hand_connections_style(),
            )
    return annotated


def plot_face_blendshapes_bar_graph(face_blendshapes):
    names = [c.category_name for c in face_blendshapes]
    scores = [c.score for c in face_blendshapes]
    ranks = range(len(names))

    fig, ax = plt.subplots(figsize=(12, 12))
    bar = ax.barh(ranks, scores)
    ax.set_yticks(ranks, names)
    ax.invert_yaxis()
    for score, patch in zip(scores, bar.patches):
        ax.text(patch.get_x() + patch.get_width(), patch.get_y(), f"{score:.4f}", va="top")
    ax.set_xlabel("Score")
    ax.set_title("Face Blendshapes")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- gif makers

def make_image_gif(loaded, mp_results, dest_path, duration):
    size = loaded.get("metadata", {}).get("size", {})
    height, width = size.get("height", 1920), size.get("width", 1080)
    canvas = np.ones((height, width, 3), dtype=np.uint8) * np.array([20, 35, 50], dtype=np.uint8)
    max_duration = size.get("duration_ms", mp_results[-1][1])
    bar_height = canvas.shape[0] // 100

    frames = []
    for res, t in mp_results:
        copy = np.copy(canvas)
        copy[-bar_height:, 0:int(                    t/max_duration        * canvas.shape[1]) ] = np.array([255, 255, 255], dtype=np.uint8)
        copy[-bar_height:,  :int(max(mp_results[ 0][1]/max_duration, 0.01) * canvas.shape[1]) ] = np.array([255,   0,   0], dtype=np.uint8)
        copy[-bar_height:,   int(min(mp_results[-1][1]/max_duration, 0.99) * canvas.shape[1]):] = np.array([255,   0,   0], dtype=np.uint8)
        img = PIL.Image.fromarray(draw_landmarks_on_image(copy, res, mesh=True))

        if res.segmentation_mask is not None:
            img.putalpha(PIL.Image.fromarray((res.segmentation_mask * 225 + 30).astype(np.uint8)))
        frames.append(img)

    frames[0].save(dest_path, save_all=True, append_images=frames[1:], optimize=False,
                   duration=duration, loop=0, transparency=0, disposal=2)


def make_world_gif(loaded, dest_path, duration):
    from plot_3d import MatPlot3D

    keys = ["pose_world_landmarks", "left_hand_world_landmarks", "right_hand_world_landmarks"]
    sizes = {k: (33 if "pose" in k else 21) for k in keys}

    points = []
    for frame in loaded["frames"]:
        parts = []
        for k in keys:
            lm = frame.get(k) or []
            parts.append(np.array([[p["x"], p["y"], p["z"]] for p in lm]) if lm else np.zeros((sizes[k], 3)))
        points.append(np.concatenate(parts, axis=0))

    pose_conn = np.array([(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS])
    hand_conn = np.array([(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS])
    connections = np.concatenate([pose_conn, hand_conn + 33, hand_conn + 33 + 21], axis=0)

    anim = MatPlot3D.animate(
        points,
        line_indexes=connections.tolist(),
        scatter_colors=["red"] * len(points),
        scatter_size=3,
        vertical_axis="y",
        invert_y=True,
        azimuth=20,
        elevation=20,
        layout="tight",
        figure_scale=6,
        azimuth_delta=0.5,
    )
    plt.close("all")
    fps = 1000.0 / duration
    anim.save(dest_path, fps=fps, dpi=100, writer="pillow", )

    # Remove white borders: crop every frame to the union of non-white content.
    with PIL.Image.open(dest_path) as gif:
        frames = [f.copy() for f in PIL.ImageSequence.Iterator(gif)]
    frames = autocrop_frames(frames)
    frames[0].save(dest_path, save_all=True, append_images=frames[1:], optimize=False,
                   duration=duration, loop=0)


def make_blendshapes_gif(mp_results, dest_path, duration):
    frames = []
    for res, ts in mp_results:
        if not res.face_blendshapes:
            continue
        fig = plot_face_blendshapes_bar_graph(res.face_blendshapes)
        fig.axes[0].set_title(f"(timestamp: {ts:,} ms)", loc="left")
        fig.axes[0].set_xlim(0, 1)
        fig.canvas.draw()
        frames.append(PIL.Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        plt.close(fig)
    if not frames:
        print("No face blendshapes found; skipping blendshapes gif.")
        return
    frames[0].save(dest_path, save_all=True, append_images=frames[1:], optimize=False,
                   duration=duration, loop=0, disposal=2)


# ---------------------------------------------------------------- main

def visualize(json_path, output_dir=".", make_image=True, make_world=True, make_blend=False):
    with open(json_path, "r") as f:
        loaded = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(json_path))[0]
    duration = frame_duration_ms(loaded)

    mp_results = deserialize_mp_results(loaded) if (make_image or make_blend) else None

    if make_image:
        dest = os.path.join(output_dir, f"{stem}_image-landmarks.gif")
        make_image_gif(loaded, mp_results, dest, duration)
        print(f"Saved {dest}")
    if make_world:
        dest = os.path.join(output_dir, f"{stem}_world3d-landmarks.gif")
        make_world_gif(loaded, dest, duration)
        print(f"Saved {dest}")
    if make_blend:
        dest = os.path.join(output_dir, f"{stem}_face_blendshapes.gif")
        make_blendshapes_gif(mp_results, dest, duration)
        print(f"Saved {dest}")

def main():
    parser = argparse.ArgumentParser(description="Create landmark visualization GIFs from a MediaPipe holistic JSON.")
    parser.add_argument("json_path", help="Path to the mediapipe holistic landmarks JSON file")
    parser.add_argument("-o", "--output-dir", default=".", help="Directory to save GIFs in (default: .)")
    parser.add_argument("-i", "--no-image", action="store_true", help="Skip the 2D image-landmarks GIF (created by default)")
    parser.add_argument("-w", "--no-world", action="store_true", help="Skip the 3D world-landmarks GIF (created by default)")
    parser.add_argument("-b", "--blend", action="store_true", help="Also create the face blendshapes GIF (skipped by default)")
    args = parser.parse_args()

    make_image = not args.no_image
    make_world = not args.no_world
    make_blend = args.blend
    if not (make_image or make_world or make_blend):
        parser.error("nothing to do: all GIFs are disabled")

    visualize(args.json_path, output_dir=args.output_dir, make_image=make_image, make_world=make_world, make_blend=make_blend)

if __name__ == "__main__":
    main()
