#!/usr/bin/env python3
"""Run VGGT-Omega on time-synchronized multi-camera videos.

Each *scene* is a group of videos (one per camera) filming the same subject.
Frames are taken at the same timestamps from every camera and passed to the
model together. One ``<scene>.<model>.safetensors`` file is written per scene.

Ways to declare scenes (they can be combined)
---------------------------------------------
1. Manifest file:       --manifest scenes.json
2. Command line:        --scene NAME VIDEO [VIDEO ...]      (repeatable)
3. Filename grouping:   --videos "videos/*.mp4" --scene-regex "(?P<scene>.+)_(?P<camera>[^_]+)"

Manifest format (relative video paths are resolved against the manifest's folder)::

    {"scenes": [
        {"name": "person251", "videos": {"front": "a.mp4", "left": "b.mp4"}},
        {"name": "person252", "videos": ["c.mp4", "d.mp4", "e.mp4"],
         "timestamps": [0.5, 1.5]},
        {"name": "person253", "videos": ["f.mp4"], "timestamp_fractions": [0, 0.5, 1]}
    ]}

Frame order given to the model is: all cameras at t0, then all cameras at t1, ...
The first camera at the first timestamp defines the world coordinate frame, so
list your reference camera first.

Examples
--------
    python infer_vggt_omega.py --checkpoint vggt_omega_1b_512.pt \\
        --manifest scenes.json --num-timestamps 8 --output-dir output

    python infer_vggt_omega.py --checkpoint vggt_omega_1b_512.pt \\
        --videos "videos/*.mp4" --scene-regex "(?P<scene>.+)_(?P<camera>[^_]+)" \\
        --gpus 0 1 --archive results.zip --delete-originals
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing
import os
import queue
import re
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import torch

log = logging.getLogger("vggt-infer")

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")


# ----------------------------------------------------------------------------
# Scene definitions
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Scene:
    name: str
    cameras: tuple[str, ...]              # order matters: first = reference camera
    videos: tuple[str, ...]               # same order as `cameras`
    timestamps: tuple[float, ...] | None  # per-scene override, in seconds
    fractions: tuple[float, ...] | None   # per-scene override, fraction of shortest video


def make_scene(name: str, videos, timestamps=None, base_dir: Path | None = None,
               fractions=None) -> Scene:
    if not re.fullmatch(r"[^/\\\0]+", name) or name in (".", ".."):
        raise ValueError(f"Invalid scene name {name!r} (it is used as a file name)")
    if isinstance(videos, dict):
        cameras, paths = list(videos.keys()), list(videos.values())
    else:
        paths = list(videos)
        cameras = [Path(p).stem for p in paths]
        if len(set(cameras)) != len(cameras):  # e.g. cam1/video.mp4, cam2/video.mp4
            cameras = [f"cam{i:02d}_{stem}" for i, stem in enumerate(cameras)]
    if not paths:
        raise ValueError(f"Scene {name!r} has no videos")

    resolved = []
    for path in paths:
        path = Path(path).expanduser()
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
        resolved.append(str(path))

    if timestamps is not None:
        timestamps = tuple(sorted({float(t) for t in timestamps}))
        if not timestamps or timestamps[0] < 0:
            raise ValueError(f"Scene {name!r}: timestamps must be a non-empty list of values >= 0")
    if fractions is not None:
        if timestamps is not None:
            raise ValueError(f"Scene {name!r}: give timestamps or timestamp_fractions, not both")
        fractions = tuple(sorted({float(f) for f in fractions}))
        if not fractions or fractions[0] < 0 or fractions[-1] > 1:
            raise ValueError(f"Scene {name!r}: timestamp_fractions must be values in [0, 1]")
    return Scene(name, tuple(cameras), tuple(resolved), timestamps, fractions)


def collect_scenes(args: argparse.Namespace) -> list[Scene]:
    scenes: list[Scene] = []

    if args.manifest:
        manifest_path = Path(args.manifest)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in data["scenes"]:
            scenes.append(make_scene(entry["name"], entry["videos"],
                                     entry.get("timestamps"), manifest_path.parent,
                                     entry.get("timestamp_fractions")))

    for entry in args.scene or []:
        if len(entry) < 2:
            raise ValueError("--scene needs a NAME followed by at least one video")
        scenes.append(make_scene(entry[0], entry[1:]))

    if args.videos:
        if not args.scene_regex:
            raise ValueError("--videos requires --scene-regex")
        pattern = re.compile(args.scene_regex)
        if "scene" not in pattern.groupindex:
            raise ValueError("--scene-regex needs a (?P<scene>...) group")

        paths = sorted({p for expr in args.videos for p in glob(expr, recursive=True)})
        if not paths:
            raise ValueError(f"No videos match {args.videos}")

        groups: dict[str, list[tuple[str, str]]] = {}
        for path in paths:
            match = pattern.fullmatch(Path(path).stem)
            if not match:
                raise ValueError(f"--scene-regex does not match filename stem of {path!r}")
            camera = match.groupdict().get("camera") or Path(path).stem
            groups.setdefault(match["scene"], []).append((camera, path))

        for name, members in groups.items():
            members.sort()
            if len({camera for camera, _ in members}) != len(members):
                raise ValueError(f"Scene {name!r} has two videos for the same camera: {members}")
            if args.reference_camera:  # move the reference camera to the front
                members.sort(key=lambda m: m[0] != args.reference_camera)
            scenes.append(make_scene(name, dict(members)))

    if not scenes:
        raise ValueError("No scenes given. Use --manifest, --scene or --videos.")
    names = [s.name for s in scenes]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"Duplicate scene names: {duplicates}")
    return scenes


# ----------------------------------------------------------------------------
# Frame extraction and prefetching
# ----------------------------------------------------------------------------
@dataclass
class PreparedScene:
    scene: Scene
    frame_dir: Path
    images: torch.Tensor  # (frames, 3, height, width), on CPU
    timestamps: list[float]
    frame_names: list[str]
    input_sizes: list[tuple[int, int]]  # (height, width) before preprocessing


def open_video(path: str) -> cv2.VideoCapture:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Video not found: {path}")
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV cannot open video: {path}")
    return capture


def video_info(path: str) -> tuple[float, float]:
    """Return (duration in seconds, frames per second)."""
    capture = open_video(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    if fps <= 0 or frame_count <= 0:
        raise RuntimeError(f"Cannot determine duration of {path}")
    return frame_count / fps, fps


def pick_timestamps(scene: Scene, args: argparse.Namespace) -> list[float]:
    """Choose timestamps that exist in every camera, based on the SHORTEST video.

    Per-scene values from the manifest take priority over the command line.
    """
    shortest, fps = min(video_info(path) for path in scene.videos)
    if scene.timestamps or scene.fractions:
        seconds, fractions = scene.timestamps, scene.fractions
    else:
        seconds, fractions = args.timestamps, args.timestamp_fractions

    if seconds:
        too_late = [t for t in seconds if t >= shortest]
        if too_late:
            raise ValueError(f"Timestamps {too_late} are beyond the shortest video ({shortest:.3f}s)")
        return sorted(set(seconds))
    if fractions:
        last_frame = max(shortest - 1.0 / fps, 0.0)  # fraction 1.0 means the last frame
        return sorted({min(f * shortest, last_frame) for f in fractions})
    return np.linspace(0.0, shortest, args.num_timestamps, endpoint=False).tolist()


def extract_camera_frames(video: str, targets: list[tuple[float, Path]],
                          exact_seek: bool) -> tuple[int, int]:
    """Save one frame per (timestamp, output path). Timestamps must be ascending.

    Default: jump to each timestamp (the decoder restarts at the keyframe before it).
    exact_seek: never jump; decode from the start and count frames. Use it if jumping
    lands on wrong frames. Assumes a constant frame rate.
    """
    capture = open_video(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        last_index = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        position = -1  # index of the last grabbed frame (exact_seek only)
        frame = None
        for timestamp, out_path in targets:
            if exact_seek:
                wanted = min(int(timestamp * fps + 0.5), last_index)  # nearest, like seeking
                moved = False
                while position < wanted:
                    if not capture.grab():
                        raise RuntimeError(f"{video}: video ended before t={timestamp:.3f}s")
                    position += 1
                    moved = True
                ok = True
                if moved:
                    ok, frame = capture.retrieve()
            else:
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
                ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"{video}: could not read a frame at t={timestamp:.3f}s")
            if not cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Could not write {out_path} (disk full?)")
        return frame.shape[0], frame.shape[1]
    finally:
        capture.release()


def prepare_scene(scene: Scene, args: argparse.Namespace, frames_root: Path,
                  preprocess: Callable) -> PreparedScene:
    timestamps = pick_timestamps(scene, args)
    # A fresh, uniquely named folder, so cleanup can never delete anything of yours.
    frame_dir = Path(tempfile.mkdtemp(prefix=f"{scene.name[:80]}_", dir=frames_root))
    try:
        # Zero-padded indices keep file order == model input order.
        paths = [[frame_dir / f"t{ti:04d}_c{ci:03d}.png" for ci in range(len(scene.videos))]
                 for ti in range(len(timestamps))]

        with ThreadPoolExecutor(max_workers=len(scene.videos)) as pool:  # one thread per camera
            futures = [
                pool.submit(extract_camera_frames, video,
                            [(t, paths[ti][ci]) for ti, t in enumerate(timestamps)],
                            args.exact_seek)
                for ci, video in enumerate(scene.videos)
            ]
            camera_sizes = [future.result() for future in futures]

        flat_paths = [str(p) for row in paths for p in row]
        images = preprocess(flat_paths, image_resolution=args.image_resolution)
        return PreparedScene(
            scene=scene,
            frame_dir=frame_dir,
            images=images,
            timestamps=timestamps,
            frame_names=[f"t={t:.3f}_{camera}.png" for t in timestamps for camera in scene.cameras],
            input_sizes=[size for _ in timestamps for size in camera_sizes],
        )
    except BaseException:
        if not args.keep_frames:
            shutil.rmtree(frame_dir, ignore_errors=True)
        raise


class ScenePrefetcher:
    """Prepares upcoming scenes in a background thread while the GPU is busy.

    Yields (scene, prepared_or_None, error_or_None). At most `depth` scenes are
    queued ahead of the one being consumed, which bounds RAM and disk usage.
    """

    def __init__(self, scenes: Iterator[Scene], prepare: Callable[[Scene], PreparedScene], depth: int):
        self._scenes = scenes
        self._prepare = prepare
        self._depth = depth
        self._pending: deque = deque()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch")

    def fill(self) -> None:
        while len(self._pending) < self._depth:
            scene = next(self._scenes, None)
            if scene is None:
                return
            self._pending.append((scene, self._executor.submit(self._prepare, scene)))

    def __iter__(self):
        self.fill()
        while self._pending:
            scene, future = self._pending.popleft()
            self.fill()  # start the next one before blocking or running the model
            try:
                prepared, error = future.result(), None
            except Exception as exc:
                prepared, error = None, exc
            yield scene, prepared, error

    def close(self, keep_frames: bool) -> None:
        for _, future in self._pending:
            future.cancel()
        self._executor.shutdown(wait=True)
        for _, future in self._pending:
            if not keep_frames and not future.cancelled() and future.exception() is None:
                shutil.rmtree(future.result().frame_dir, ignore_errors=True)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def import_vggt(repo: str | None):
    if repo:
        sys.path.insert(0, str(Path(repo).resolve()))
    try:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
    except ImportError as exc:
        raise ImportError("Cannot import vggt_omega. Run `pip install -e vggt-omega` "
                          "or pass --vggt-repo /path/to/vggt-omega") from exc
    return VGGTOmega, load_and_preprocess_images, encoding_to_camera


def load_model(model_class, checkpoint: str, device: torch.device):
    model = model_class(autocast=False).eval()  # autocast is handled in run_model
    # mmap avoids holding a second full copy of the weights in system RAM.
    state_dict = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state_dict)
    del state_dict
    return model.to(device)


def resolve_precision(device: torch.device, requested: str) -> str:
    """Turn --precision into the dtype actually used on this device."""
    if device.type != "cuda":
        return "fp32"
    # Do not use torch.cuda.is_bf16_supported(): it can return True for GPUs that only
    # emulate bf16 (e.g. T4), where memory-efficient attention is unavailable.
    native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8
    if requested == "auto":
        return "bf16" if native_bf16 else "fp16"
    if requested == "bf16" and not native_bf16:
        log.warning("[%s] this GPU has no native bf16; expect very high memory use. "
                    "Prefer --precision fp16.", device)
    return requested


def run_model(model, images: torch.Tensor, device: torch.device, precision: str,
              args: argparse.Namespace) -> dict[str, torch.Tensor]:
    """images: (scenes, frames, 3, H, W). Returns predictions on the CPU."""
    precision_context = attention_context = contextlib.nullcontext()
    if device.type == "cuda":
        if precision != "fp32":
            dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            precision_context = torch.autocast("cuda", dtype=dtype)
        if args.attention == "efficient":
            from torch.nn.attention import SDPBackend, sdpa_kernel
            attention_context = sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])

    with torch.inference_mode(), precision_context, attention_context:
        predictions = model(images.to(device, non_blocking=True))
    return {key: value.detach().cpu() for key, value in predictions.items()}


# ----------------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------------
OUTPUT_NOTES = """\
Tensors keep a leading batch dimension of 1. Frame order: all cameras at t0, then t1, ...
Extrinsics are camera-from-world (OpenCV). Intrinsics refer to the preprocessed images.

depth_conf was min-max normalized per frame to uint8. Restore it with:
    low, high = loaded['depth_conf_low_and_high']
    depth_conf = loaded['depth_conf'].float() / 255 * (high - low) + low

Unproject depth to world points (from vggt-omega/demo_gradio.py), using
depth[0, ..., 0], intrinsics[0] and extrinsics[0]:
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    cam = np.stack([(x - cx) / fx * depth, (y - cy) / fy * depth, depth], -1)
    world = np.einsum('sij,shwj->shwi', R.transpose(0, 2, 1), cam - t[:, None, None, :])
"""


def output_path_for(scene: Scene, args: argparse.Namespace, timestamps: list[float]) -> Path:
    model_tag = Path(args.checkpoint).stem.replace("_", "-")
    suffix = f".{model_tag}.safetensors"
    stem = scene.name
    if args.timestamps_in_name:
        stem = f"{scene.name}_t=" + ",".join(f"{t:.3f}" for t in timestamps)
        if len((stem + suffix + ".partial").encode()) > 255:  # file system name limit
            stem = f"{scene.name}_t={timestamps[0]:.3f}..{timestamps[-1]:.3f},n={len(timestamps)}"
    return Path(args.output_dir) / (stem + suffix)


def expected_output(scene: Scene, args: argparse.Namespace) -> Path | None:
    """Output path before processing. None if the name depends on unreadable videos."""
    if not args.timestamps_in_name:
        return output_path_for(scene, args, [])
    try:
        return output_path_for(scene, args, pick_timestamps(scene, args))
    except Exception:
        return None  # the loader will hit the same error and report it for this scene


def save_scene(prepared: PreparedScene, predictions: dict[str, torch.Tensor],
               encoding_to_camera: Callable, args: argparse.Namespace,
               precision: str, device_label: str) -> Path:
    from safetensors.torch import save_file

    extrinsics, intrinsics = encoding_to_camera(
        predictions["pose_enc"].float(), predictions["images"].shape[-2:])

    confidence = predictions["depth_conf"].float()
    low = confidence.amin(dim=(-2, -1), keepdim=True)
    high = confidence.amax(dim=(-2, -1), keepdim=True)
    quantized = (confidence - low) / (high - low).clamp_min(1e-8) * 255

    tensors = {
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
        "pose_enc": predictions["pose_enc"],
        "depth": predictions["depth"],
        "depth_conf": quantized.round().clamp(0, 255).to(torch.uint8),
        "depth_conf_low_and_high": torch.stack([low, high]),
        "images": (predictions["images"] * 255).round().clamp(0, 255).to(torch.uint8),
        "input_heights": torch.tensor([h for h, _ in prepared.input_sizes], dtype=torch.int32),
        "input_widths": torch.tensor([w for _, w in prepared.input_sizes], dtype=torch.int32),
        "camera_and_register_tokens": predictions["camera_and_register_tokens"],
    }
    # clone(): a sliced batch would otherwise serialize the whole batch's storage.
    tensors = {key: value.contiguous().clone() for key, value in tensors.items()}

    metadata = {
        "scene": prepared.scene.name,
        "image_names": json.dumps(prepared.frame_names),
        "cameras": json.dumps(prepared.scene.cameras),
        "videos": json.dumps([p.replace("\\", "/") for p in prepared.scene.videos]),
        "timestamps": json.dumps(prepared.timestamps),
        "device_name": device_label,
        "notes": OUTPUT_NOTES,
    }
    if precision != "fp32":  # fp32 is the checkpoint's own precision
        metadata["precision"] = precision

    out_path = output_path_for(prepared.scene, args, prepared.timestamps)
    partial = out_path.with_name(out_path.name + ".partial")
    try:
        save_file(tensors, str(partial), metadata=metadata)
        os.replace(partial, out_path)  # never leaves a half-written file behind as "done"
    finally:
        partial.unlink(missing_ok=True)
    return out_path


# ----------------------------------------------------------------------------
# Per-device worker
# ----------------------------------------------------------------------------
def process_scenes(device_name: str, scenes: Iterator[Scene], args: argparse.Namespace,
                   frames_root: Path, report: Callable[[str, str | None, str], None],
                   load_lock=None) -> None:
    """Consume scenes on one device. Calls report(scene_name, error_or_None, device)."""
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    precision = resolve_precision(device, args.precision)
    device_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    log.info("[%s] %s, precision %s", device_name, device_label, precision)
    model_class, preprocess, encoding_to_camera = import_vggt(args.vggt_repo)

    def release(prepared: PreparedScene) -> None:
        if not args.keep_frames:
            shutil.rmtree(prepared.frame_dir, ignore_errors=True)

    def fail(name: str, exc: BaseException) -> None:
        report(name, f"{type(exc).__name__}: {exc}", device_name)

    def run_batch(batch: list[PreparedScene]) -> None:
        out_of_memory = False
        try:
            predictions = run_model(model, torch.stack([p.images for p in batch]), device, precision, args)
        except torch.cuda.OutOfMemoryError as exc:
            if len(batch) == 1:
                fail(batch[0].scene.name, RuntimeError(
                    f"GPU out of memory with {len(batch[0].images)} frames. Use fewer timestamps, "
                    f"a smaller --image-resolution, or --resize-mode max_size. ({exc})"))
                release(batch[0])
                torch.cuda.empty_cache()
                return
            out_of_memory = True  # retry outside `except` so the failed tensors are freed
        except Exception as exc:
            for prepared in batch:
                fail(prepared.scene.name, exc)
                release(prepared)
            return

        if out_of_memory:
            log.warning("[%s] batch of %d ran out of memory; retrying one by one", device_name, len(batch))
            torch.cuda.empty_cache()
            for prepared in batch:
                run_batch([prepared])
            return

        for index, prepared in enumerate(batch):
            try:
                single = {k: v[index:index + 1] for k, v in predictions.items()}
                save_scene(prepared, single, encoding_to_camera, args,
                           precision, device_label)
                report(prepared.scene.name, None, device_name)
            except Exception as exc:
                fail(prepared.scene.name, exc)
            finally:
                release(prepared)

    def preprocess_with_mode(paths, image_resolution):
        return preprocess(paths, mode=args.resize_mode, image_resolution=image_resolution)

    prefetcher = ScenePrefetcher(
        scenes,
        lambda scene: prepare_scene(scene, args, frames_root, preprocess_with_mode),
        depth=args.prefetch or args.batch_size,
    )
    batch: list[PreparedScene] = []
    try:
        prefetcher.fill()  # extract the first frames while the model loads
        with load_lock or contextlib.nullcontext():  # one load at a time to limit RAM spikes
            log.info("[%s] loading model", device_name)
            model = load_model(model_class, args.checkpoint, device)

        for scene, prepared, error in prefetcher:
            if error is not None:
                fail(scene.name, error)
                continue
            # Only scenes with identical (frames, H, W) can share a batch.
            if batch and batch[0].images.shape != prepared.images.shape:
                run_batch(batch)
                batch = []
            batch.append(prepared)
            if len(batch) == args.batch_size:
                run_batch(batch)
                batch = []
        if batch:
            run_batch(batch)
            batch = []
    finally:
        for prepared in batch:
            release(prepared)
        prefetcher.close(args.keep_frames)


def gpu_process(device_name, task_queue, result_queue, load_lock, args, frames_root) -> None:
    configure_logging()
    # Scenes are pulled on demand, so a faster GPU naturally takes more of them.
    scenes = iter(task_queue.get, None)
    process_scenes(device_name, scenes, args, frames_root,
                   lambda *result: result_queue.put(result), load_lock)


def run_on_devices(devices: list[str], scenes: list[Scene], args: argparse.Namespace,
                   frames_root: Path, report: Callable) -> None:
    if len(devices) == 1 or len(scenes) == 1:
        process_scenes(devices[0], iter(scenes), args, frames_root, report)
        return

    context = multiprocessing.get_context("spawn")  # required for CUDA
    task_queue, result_queue = context.Queue(), context.Queue()
    load_lock = context.Lock()
    devices = devices[: len(scenes)]
    for scene in scenes:
        task_queue.put(scene)
    for _ in devices:
        task_queue.put(None)

    workers = [context.Process(target=gpu_process, name=device,
                               args=(device, task_queue, result_queue, load_lock, args, frames_root))
               for device in devices]
    for worker in workers:
        worker.start()
    try:
        while True:
            alive = any(worker.is_alive() for worker in workers)
            try:
                report(*result_queue.get(timeout=1.0))
            except queue.Empty:
                if not alive:
                    break
    finally:
        for worker in workers:
            worker.join(timeout=30)
            if worker.is_alive():
                worker.terminate()
            elif worker.exitcode != 0:
                log.error("Worker %s exited with code %s", worker.name, worker.exitcode)
        task_queue.cancel_join_thread()


# ----------------------------------------------------------------------------
# Archiving
# ----------------------------------------------------------------------------
def archive_outputs(files: list[Path], archive: Path, delete_originals: bool) -> None:
    partial = archive.with_name(archive.name + ".partial")
    archive.parent.mkdir(parents=True, exist_ok=True)
    expected = {f.name: f.stat().st_size for f in files}
    try:
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file in files:
                    zf.write(file, arcname=file.name)
            with zipfile.ZipFile(partial) as zf:  # verify before deleting anything
                if zf.testzip() is not None:
                    raise OSError("Archive failed its integrity check")
                stored = {info.filename: info.file_size for info in zf.infolist()}
        else:
            mode = "w" if archive.name.endswith(".tar") else "w:gz"
            with tarfile.open(partial, mode) as tf:
                for file in files:
                    tf.add(file, arcname=file.name)
            with tarfile.open(partial) as tf:
                stored = {member.name: member.size for member in tf.getmembers()}
        if stored != expected:
            raise OSError("Archive contents do not match the output files")
        os.replace(partial, archive)
    finally:
        partial.unlink(missing_ok=True)

    log.info("Archived %d file(s) to %s (%.1f MB)", len(files), archive, archive.stat().st_size / 1e6)
    if delete_originals:
        for file in files:
            file.unlink()
        log.info("Deleted the original output files")


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    group = parser.add_argument_group("scenes")
    group.add_argument("--manifest", help="JSON file describing scenes")
    group.add_argument("--scene", action="append", nargs="+", metavar=("NAME", "VIDEO"),
                       help="one scene: a name followed by its videos (repeatable)")
    group.add_argument("--videos", nargs="+", help="video paths/globs to group with --scene-regex")
    group.add_argument("--scene-regex", help="regex on the filename stem with (?P<scene>) "
                                             "and optionally (?P<camera>)")
    group.add_argument("--reference-camera", help="camera (from --scene-regex) to put first")

    group = parser.add_argument_group("sampling")
    when = group.add_mutually_exclusive_group()
    when.add_argument("--num-timestamps", type=int, default=4,
                      help="evenly spaced over the shortest video (default: %(default)s)")
    when.add_argument("--timestamps", type=float, nargs="+", help="explicit times in seconds")
    when.add_argument("--timestamp-fractions", type=float, nargs="+",
                      help="times as fractions [0, 1] of the shortest video's duration")
    group.add_argument("--exact-seek", action="store_true",
                       help="decode from the start and count frames instead of seeking")

    group = parser.add_argument_group("model")
    group.add_argument("--checkpoint", required=True, help="path to vggt_omega_1b_512.pt")
    group.add_argument("--vggt-repo", help="vggt-omega checkout, if it is not pip-installed")
    group.add_argument("--image-resolution", type=int, default=512)
    group.add_argument("--resize-mode", choices=["balanced", "max_size"], default="balanced",
                       help="max_size uses less GPU memory")
    group.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    group.add_argument("--attention", choices=["efficient", "auto"], default="efficient")

    group = parser.add_argument_group("execution")
    group.add_argument("--gpus", nargs="+", default=["0"],
                       help="GPU ids (e.g. 0 1), 'all', or 'cpu' (default: 0)")
    group.add_argument("--batch-size", type=int, default=1, help="scenes per forward pass per GPU")
    group.add_argument("--prefetch", type=int,
                       help="scenes prepared ahead per GPU (default: batch size)")
    group.add_argument("--frames-dir", help="parent folder for temporary frames "
                                            "(default: system temp folder)")
    group.add_argument("--keep-frames", action="store_true", help="do not delete extracted frames")

    group = parser.add_argument_group("output")
    group.add_argument("--output-dir", default="output")
    group.add_argument("--timestamps-in-name", action="store_true",
                       help="name outputs <scene>_t=0.123,1.567.<model>.safetensors")
    group.add_argument("--overwrite", action="store_true",
                       help="recompute existing outputs and replace an existing archive")
    group.add_argument("--archive", help="bundle this run's outputs into NAME(.zip|.tar|.tar.gz)")
    group.add_argument("--delete-originals", action="store_true",
                       help="delete output files after they are verified in the archive")

    args = parser.parse_args(argv)
    if min(args.num_timestamps, args.batch_size) < 1 or (args.prefetch is not None and args.prefetch < 1):
        parser.error("--num-timestamps, --batch-size and --prefetch must be at least 1")
    if args.timestamps and min(args.timestamps) < 0:
        parser.error("--timestamps must be >= 0")
    if args.timestamp_fractions and not all(0 <= f <= 1 for f in args.timestamp_fractions):
        parser.error("--timestamp-fractions must be in [0, 1]")
    if args.delete_originals and not args.archive:
        parser.error("--delete-originals requires --archive")
    if args.archive and not args.archive.endswith(ARCHIVE_SUFFIXES):
        args.archive += ".zip"
    return args


def resolve_devices(gpus: list[str]) -> list[str]:
    if gpus == ["cpu"]:
        return ["cpu"]
    if not torch.cuda.is_available():
        raise ValueError("No CUDA GPU is available (use --gpus cpu to force a very slow CPU run)")
    available = torch.cuda.device_count()
    ids = list(range(available)) if gpus == ["all"] else [int(g) for g in gpus]
    if len(set(ids)) != len(ids) or any(i < 0 or i >= available for i in ids):
        raise ValueError(f"Invalid --gpus {gpus}; available ids are 0..{available - 1}")
    return [f"cuda:{i}" for i in ids]


def configure_logging() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)
    log.setLevel(logging.INFO)  # keep third-party INFO chatter out


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    try:
        scenes = collect_scenes(args)
        archive = Path(args.archive).resolve() if args.archive else None
        if archive and archive.exists() and not args.overwrite:
            raise ValueError(f"{archive} already exists (use --overwrite or another name)")
        if not os.path.isfile(args.checkpoint):
            raise ValueError(f"Checkpoint not found: {args.checkpoint}")

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        outputs = {s.name: expected_output(s, args) for s in scenes}
        todo = [s for s in scenes if args.overwrite
                or outputs[s.name] is None or not outputs[s.name].exists()]
        if len(todo) < len(scenes):
            log.info("Skipping %d scene(s) with existing outputs (--overwrite to redo)",
                     len(scenes) - len(todo))
        devices = resolve_devices(args.gpus) if todo else []
    except (ValueError, KeyError, TypeError, OSError, re.error) as exc:
        log.error("%s: %s", type(exc).__name__, exc)
        return 2

    results: dict[str, str | None] = {}
    lock = threading.Lock()

    def report(name: str, error: str | None, device: str) -> None:
        with lock:
            results[name] = error
            progress = f"[{len(results)}/{len(todo)}]"
        if error:
            log.error("%s %s failed on %s: %s", progress, name, device, error)
        else:
            log.info("%s %s saved (%s)", progress, name, device)

    started = time.time()
    if todo:
        if args.frames_dir:
            Path(args.frames_dir).mkdir(parents=True, exist_ok=True)
        frames_root = Path(tempfile.mkdtemp(prefix="vggt_frames_", dir=args.frames_dir))
        try:
            run_on_devices(devices, todo, args, frames_root, report)
        finally:
            if not args.keep_frames:
                shutil.rmtree(frames_root, ignore_errors=True)
            else:
                log.info("Frames kept in %s", frames_root)

    failed = [s.name for s in todo if results.get(s.name, "not processed") is not None]
    log.info("Done in %.1fs: %d succeeded, %d failed, %d skipped", time.time() - started,
             len(todo) - len(failed), len(failed), len(scenes) - len(todo))
    if failed:
        log.error("Failed scenes: %s", ", ".join(failed))

    if archive:
        files = [outputs[s.name] for s in scenes if s.name not in failed]
        if files:
            archive_outputs(files, archive, args.delete_originals)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
