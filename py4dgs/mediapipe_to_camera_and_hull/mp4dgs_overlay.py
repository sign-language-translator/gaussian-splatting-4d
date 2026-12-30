"""Draw an exported skeleton and/or MediaPipe landmarks on one of the scene's videos.

    python mp4dgs_overlay.py SCENE.skeleton3d.json VIDEO.mp4            # -> VIDEO_skeleton.mp4
    python mp4dgs_overlay.py VIDEO.landmarks.json VIDEO.mp4             # -> VIDEO_landmarks.mp4
    python mp4dgs_overlay.py SCENE.skeleton3d.json VIDEO.landmarks.json VIDEO.mp4
                                                                        # -> VIDEO_overlay.mp4

The video comes last; the one or two JSON files before it can be in either order.
The output goes to the current directory; -o takes another directory or a file name.
An exported skeleton3d file has its 3D points projected through the estimated camera
(warm colours: yellow, orange, red). An original MediaPipe input file has its image
landmarks drawn as they are, with no camera and no time offset (cool colours: cyan,
blue, violet); give it the landmarks of that same video. With both, the MediaPipe
lines are thicker and underneath, so they stay visible where the two agree.

The hands of the body pose are outlined wrist - pinky - index - thumb - wrist
(left 15-17-19-21, right 16-18-20-22).

    ... --speed 0.25                      slow motion (above 1 speeds up)
    ... --stride 3                        a new frame only every 3rd, same duration
    ... --start 0.6 --end 1.3             only this time range (seconds of the video)
    ... --crop 100 200 500 900            fixed corners x0 y0 x1 y1 (pixels, or 0..1)
    ... --follow right-hand               tracked crop: left-hand, right-hand, hands, face
    ... --grid 6                          a picture with 6 columns instead of a video
    ... --grid 4x3                        12 frames spread over the range

Needs numpy and OpenCV only. ffmpeg, if installed, is used to write H.264.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

POSE_EDGES = [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16),
              (15, 17), (17, 19), (19, 21), (21, 15),       # left hand outline
              (16, 18), (18, 20), (20, 22), (22, 16),       # right hand outline
              (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32),
              (0, 7), (0, 8)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
              (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
PARTS = ("pose", "left_hand", "right_hand", "face")
COLOURS = {                                                                 # BGR
    "skeleton": {"pose": (0, 230, 255), "left_hand": (0, 140, 255),          # yellow, orange,
                 "right_hand": (40, 40, 255), "face": (150, 220, 255)},      # red, peach
    "mediapipe": {"pose": (255, 230, 0), "left_hand": (255, 110, 30),        # cyan, blue,
                  "right_hand": (255, 60, 190), "face": (255, 200, 170)},    # violet, lavender
}
FOLLOW = {"left-hand": ["left_hand"], "right-hand": ["right_hand"],
          "hands": ["left_hand", "right_hand"], "face": ["face"]}
# body pose points of each hand, so --follow still tracks when the hand landmarks are missing
POSE_HANDS = {"left_hand": [15, 17, 19, 21], "right_hand": [16, 18, 20, 22]}


def pick_camera(meta, video, name=None):
    """the camera named by --camera, else by an underscore separated part of the file name"""
    cameras = {c["name"].lower(): c for c in meta["cameras"]}
    if name and name.lower() not in cameras:
        sys.exit(f"no camera called '{name}'; the skeleton file has {', '.join(cameras)}")
    wanted = [name] if name else Path(video).stem.split("_")[::-1]
    for part in wanted:
        if part.lower() in cameras:
            return cameras[part.lower()]
    sys.exit(f"cannot tell which camera '{Path(video).name}' is; pass --camera with one of "
             f"{', '.join(cameras)}")


class Skeleton:
    """the parts to draw, per frame, in pixels of the video"""

    def __init__(self, data, width, height, camera=None):
        """camera: one of the export's cameras, or None for an input landmarks file"""
        meta = data["metadata"]
        self.times = np.array([f["timestamp_ms"] for f in data["frames"]], float)
        self.period = float(np.median(np.diff(self.times))) if len(self.times) > 1 else 1000 / 30
        self.edges = {"pose": POSE_EDGES, "left_hand": HAND_EDGES, "right_hand": HAND_EDGES,
                      "face": [(a, b) for loop in meta["contours"].get("face", {}).values()
                               for a, b in zip(loop, loop[1:])]}
        if camera is None:
            self.offset = 0.0
            self.points = [{part: np.array([[p["x"] * width, p["y"] * height]
                                            for p in frame[f"{part}_landmarks"]], float)
                            for part in PARTS if frame.get(f"{part}_landmarks")}
                           for frame in data["frames"]]
            return
        self.offset = camera["time_offset_ms"]
        R, t, K = (np.array(camera[k], float) for k in ("R_world_to_cam", "t_world_to_cam", "K"))
        K = np.diag([width / camera["width"], height / camera["height"], 1]) @ K
        self.points = []                                   # per frame {part: (N,2)}
        for frame in data["frames"]:
            got = {}
            for part in PARTS:
                lm = frame[f"{part}_world_landmarks"]
                if lm:
                    X = np.array([[p[k] if p[k] is not None else np.nan for k in "xyz"]
                                  for p in lm], float) @ R.T + t
                    uv = X @ K.T
                    got[part] = np.where(X[:, 2:] > 0.05, uv[:, :2] / uv[:, 2:], np.nan)
            self.points.append(got)

    def at(self, video_seconds):
        """parts at this moment of the video; empty outside the exported timestamps"""
        t = video_seconds * 1000 - self.offset
        k = int(np.abs(self.times - t).argmin())
        return self.points[k] if abs(self.times[k] - t) <= 0.75 * self.period else {}


def draw(image, got, edges, parts, view, scale, colours, tidy=True, width=1.0):
    """draw on an already cropped and resized image; `view` is the crop (x0, y0, ...)"""
    thickness = max(1, round(min(image.shape[:2]) / 500 * width))
    for part in parts:
        if part not in got:
            continue
        uv = (got[part] - view[:2]) * scale
        ok = np.isfinite(uv).all(1) & (np.abs(np.nan_to_num(uv)) < 1e5).all(1)
        if part == "pose" and tidy and "face" in parts and "face" in got:
            ok[:11] = False             # the face contours replace the body's head points
        fixed = np.round(np.nan_to_num(uv) * 16).astype(int)          # 1/16 pixel precision
        for a, b in edges[part]:
            if ok[a] and ok[b]:
                cv2.line(image, fixed[a], fixed[b], colours[part], thickness, cv2.LINE_AA, 4)
        if part != "face":
            for p in fixed[ok]:
                cv2.circle(image, p, 16 * (thickness + 1), colours[part], -1, cv2.LINE_AA, 4)


def views(skeletons, seconds, args, width, height):
    """the crop (x0, y0, x1, y1) of the source for every moment in `seconds`"""
    n = len(seconds)
    if args.crop:
        c = np.array(args.crop, float)
        if c.max() <= 1:
            c *= [width, height, width, height]
        x0, x1 = sorted(np.clip(c[[0, 2]], 0, width))
        y0, y1 = sorted(np.clip(c[[1, 3]], 0, height))
        if x1 - x0 < 8 or y1 - y0 < 8:
            sys.exit("--crop is empty or outside the video")
        return np.tile([x0, y0, x1, y1], (n, 1))
    if not args.follow:
        return np.tile([0.0, 0.0, width, height], (n, 1))
    centre, extent = np.full((n, 2), np.nan), []
    for i, s in enumerate(seconds):
        pts = []
        for skeleton in skeletons:                       # the box covers every file given
            got = skeleton.at(s)
            for part in FOLLOW[args.follow]:
                if part in got:
                    pts.append(got[part])
                if part in POSE_HANDS and "pose" in got:
                    pts.append(got["pose"][POSE_HANDS[part]])
        if pts:
            pts = np.concatenate(pts)
            pts = pts[np.isfinite(pts).all(1)]
        if len(pts):
            lo, hi = pts.min(0), pts.max(0)
            centre[i], size = (lo + hi) / 2, (hi - lo).max()
            extent.append(size)
    have = np.flatnonzero(np.isfinite(centre[:, 0]))
    if not len(have):
        sys.exit(f"the file has no {args.follow} in this time range")
    for k in range(2):                                   # hold / glide through gaps
        centre[:, k] = np.interp(np.arange(n), have, centre[have, k])
    half = max(1, min(6, (n - 1) // 2))                  # steady camera
    weights = np.hanning(2 * half + 3)[1:-1]
    padded = np.pad(centre, ((half, half), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(padded[:, k], weights / weights.sum(), "valid")
                       for k in range(2)], 1)
    side = float(np.percentile(extent, 95)) * args.pad   # one box size: no zoom pumping
    side = float(np.clip(side, 32, max(width, height)))
    return np.c_[smooth - side / 2, smooth + side / 2]   # may leave the frame: black there


def cut(image, view, out_size):
    """crop (padding with black outside the frame) and resize to (w, h)"""
    x0, y0, x1, y1 = view
    sx, sy = out_size[0] / (x1 - x0), out_size[1] / (y1 - y0)
    M = np.float64([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]])
    return cv2.warpAffine(image, M, out_size, flags=cv2.INTER_AREA if sx < 1 else cv2.INTER_CUBIC)


class Reader:
    """frames by index, read forwards (seeking is inaccurate in many videos)"""

    def __init__(self, cap):
        self.cap, self.index, self.image = cap, -1, None

    def __call__(self, wanted):
        while self.index < wanted:
            if not self.cap.grab():
                break
            self.index += 1
            if self.index >= wanted:
                ok, image = self.cap.retrieve()
                if ok:
                    self.image = image
        return self.image


class Writer:
    def __init__(self, path, fps, size, codec="h264"):
        self.process = self.writer = None
        if shutil.which("ffmpeg"):
            self.process = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.6f}", "-i", "-", "-an",
                 "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path)],
                stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)

    def write(self, image):
        if self.process:
            self.process.stdin.write(image.tobytes())
        else:
            self.writer.write(image)

    def close(self):
        if self.process:
            self.process.stdin.close()
            if self.process.wait():
                sys.exit("ffmpeg could not write the video")
        else:
            self.writer.release()


def even(v):
    return max(2, int(round(v / 2)) * 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", metavar="JSON... VIDEO",
                    help="<scene>.skeleton3d.json and/or an original input landmarks JSON, "
                         "then the video")
    ap.add_argument("-o", "--out",
                    help="output file, or a directory to use the default name in: VIDEO_skeleton.mp4, "
                         "_landmarks.mp4, _overlay.mp4 (both) or _grid.jpg (default: that name in "
                         "the current directory)")
    ap.add_argument("--camera", help="camera name, if the file name does not contain it "
                                      "(skeleton3d files only)")
    ap.add_argument("--stride", type=int, default=1,
                    help="show every Nth frame, held so the duration stays the same")
    ap.add_argument("--speed", type=float, default=1.0, help="0.25 = 4x slower, 2 = 2x faster")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, help="seconds")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--crop", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                       help="corners in video pixels, or fractions if all are <= 1")
    where.add_argument("--follow", choices=list(FOLLOW), help="crop that tracks a part")
    ap.add_argument("--pad", type=float, default=1.6, help="--follow box size / part size")
    ap.add_argument("--grid", metavar="COLS[xROWS]",
                    help="write one picture: COLS uses every --stride'th frame, "
                         "COLSxROWS spreads that many frames over the range")
    ap.add_argument("--height", type=int,
                    help="output height in pixels (tile height with --grid)")
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--no-label", action="store_true", help="no time stamp in the corner")
    ap.add_argument("--codec", type=str, default="h264", help="video fourcc to use (default h264, e.g. mp4v)")
    a = ap.parse_intermixed_args(argv)                    # options may go between files
    if not 2 <= len(a.files) <= 3:
        ap.error("give one or two JSON files, then the video")
    *paths, a.video = a.files
    if a.stride < 1 or a.speed <= 0:
        ap.error("--stride must be at least 1 and --speed above 0")

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    if not ok:
        sys.exit(f"no frames in {a.video}")
    height, width = first.shape[:2]
    cap.release()
    cap = cv2.VideoCapture(a.video)

    layers = {}                              # "skeleton" / "mediapipe" -> (Skeleton, source)
    for path in paths:
        data = json.loads(Path(path).read_text())
        camera = None
        if "cameras" in data["metadata"]:
            kind = "skeleton"
            camera = pick_camera(data["metadata"], a.video, a.camera)
            size_of, source = (camera["width"], camera["height"]), f"camera {camera['name']}"
        else:
            kind = "mediapipe"
            size = data["metadata"]["size"]
            size_of, source = (size["width"], size["height"]), "input image landmarks"
        if kind in layers:
            ap.error(f"two {kind} files; give at most one skeleton3d and one landmarks file")
        if abs(width / height - size_of[0] / size_of[1]) > 0.01:
            print(f"warning: the video is {width}x{height} but the {source} belong to "
                  f"{size_of[0]}x{size_of[1]}; is this the right video?")
        layers[kind] = (Skeleton(data, width, height, camera), source)
    # MediaPipe first, so the skeleton is drawn on top
    layers = {kind: layers[kind] for kind in ("mediapipe", "skeleton") if kind in layers}
    both = len(layers) == 2

    begin = max(0, int(round(a.start * fps)))
    end = total if a.end is None else min(total, int(round(a.end * fps)) + 1)
    if end <= begin:
        sys.exit("nothing between --start and --end")

    # which source frame each output frame shows
    if a.grid:
        cols, _, rows = a.grid.lower().partition("x")
        cols, rows = int(cols), int(rows) if rows else 0
        if cols < 1 or rows < 0:
            ap.error("--grid needs positive numbers")
        if rows:
            index = np.unique(np.round(np.linspace(begin, end - 1, cols * rows)).astype(int))
        else:
            index = np.arange(begin, end, a.stride)
            if len(index) > 200:
                sys.exit(f"{len(index)} tiles; use --stride, --start/--end or COLSxROWS")
    else:
        count = max(1, int(round((end - begin) / a.speed)))
        index = begin + np.minimum((np.arange(count) * a.speed + 1e-6).astype(int),
                                   end - begin - 1)
        index = begin + (index - begin) // a.stride * a.stride

    seconds = index / fps
    boxes = views([s for s, _ in layers.values()], seconds, a, width, height)
    bw, bh = boxes[0, 2] - boxes[0, 0], boxes[0, 3] - boxes[0, 1]
    out_h = a.height or (360 if a.grid else 720 if a.follow else
                         max(int(bh), 480) if a.crop else height)
    size = (even(out_h * bw / bh), even(out_h))

    name = Path(a.video).stem + ("_grid.jpg" if a.grid else "_overlay.mp4" if both else
                                 "_skeleton.mp4" if "skeleton" in layers else "_landmarks.mp4")
    out = Path(a.out or ".")
    # a directory: one that exists, or a path with a trailing slash or no extension
    if out.is_dir() or (a.out and (a.out.endswith(("/", "\\")) or not out.suffix)):
        out.mkdir(parents=True, exist_ok=True)
        out = out / name
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
    if out.resolve() == Path(a.video).resolve():
        sys.exit("--out would overwrite the input video")

    read = Reader(cap)
    writer = None if a.grid else Writer(out, fps, size, codec=a.codec)
    tiles = []
    for i, view, s in zip(index, boxes, seconds):
        image = cut(read(int(i)), view, size)
        for kind, (skeleton, _) in layers.items():
            draw(image, skeleton.at(s), skeleton.edges, a.parts, view,
                 np.array([size[0] / bw, size[1] / bh]), COLOURS[kind],
                 tidy=kind == "skeleton", width=1.5 if both and kind == "mediapipe" else 1.0)
        if not a.no_label:
            text, scale_text = f"{s:.3f}s", size[1] / 900 + 0.3
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale_text, 1)
            cv2.rectangle(image, (0, 0), (w + 10, h + 10), (0, 0, 0), -1)
            cv2.putText(image, text, (5, h + 5), cv2.FONT_HERSHEY_SIMPLEX, scale_text,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if both:                                  # legend, each name in its pose colour
                y = 2 * h + 20
                for kind in layers:
                    (kw, _), _ = cv2.getTextSize(kind, cv2.FONT_HERSHEY_SIMPLEX, scale_text, 1)
                    cv2.rectangle(image, (0, y - h - 5), (kw + 10, y + 5), (0, 0, 0), -1)
                    cv2.putText(image, kind, (5, y), cv2.FONT_HERSHEY_SIMPLEX, scale_text,
                                COLOURS[kind]["pose"], 1, cv2.LINE_AA)
                    y += h + 10
        if writer:
            writer.write(image)
        else:
            tiles.append(image)
    if writer:
        writer.close()
    else:
        cols = min(cols, len(tiles))
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        sheet = np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])
        if not cv2.imwrite(str(out), sheet):
            sys.exit(f"could not write {out} (too large? use --height)")
    print(f"wrote {out}  ({len(index)} {'tiles' if a.grid else 'frames'}, {', '.join(src for _, src in layers.values())})")


if __name__ == "__main__":
    main()
