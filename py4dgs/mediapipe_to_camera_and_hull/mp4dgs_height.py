#!/usr/bin/env python3
"""Standing height per scene from MediaPipe Holistic JSONs only (needs numpy).

    python mp4dgs_height.py DATA_DIR --csv heights.csv          # thousands of scenes
    python mp4dgs_height.py scene254_*.json                     # a few files

Files of one scene share a name apart from the underscore separated camera part:
alarm_scene254_front-low.*.json and alarm_scene254_left.*.json -> alarm_scene254.
Files named only by camera (front.*.json) are grouped by their folder.

Height = legs + torso + neck (limb lengths, so sitting is fine) plus 0.21 m for
head top and ankle to floor. Pass the value (or a per person average) to
`mp4dgs.py --scale-height`.
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

POSITION_WORDS = {"front", "back", "left", "right", "high", "low", "top", "bottom"}
HEAD_AND_FOOT_M = 0.13 + 0.08            # same constants as mp4dgs.height_estimate
USED = [7, 8, 11, 12, 23, 24, 25, 26, 27, 28]


def scene_name(path):
    stem = re.sub(r"^[0-9a-f]{8}-", "", Path(path).name).split(".")[0]
    parts = [p for p in stem.split("_")
             if not POSITION_WORDS & set(re.split(r"[^a-z]+", p.lower()))]
    return str(Path(path).parent / "_".join(parts))   # only a camera name: the folder


def read_landmarks(path):
    """(frames, 33, 3) world landmarks and (frames, 33) visibility"""
    text = Path(path).read_text().strip()
    try:
        data = json.loads(text)
        records = data if isinstance(data, list) else data.get("frames", [data])
    except json.JSONDecodeError:                       # JSON lines
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    X, V = [], []
    for r in records:
        lm = r.get("pose_world_landmarks")
        if not lm:
            continue
        if isinstance(lm[0], list):                    # [[...33]] form
            lm = lm[0]
        X.append([(p["x"], p["y"], p["z"]) for p in lm])
        V.append([p.get("visibility", 1.0) * p.get("presence", 1.0) for p in lm])
    return np.array(X, float).reshape(-1, 33, 3), np.array(V, float).reshape(-1, 33)


def estimate(X, V, min_visibility=0.5):
    """height and its segments from pooled frames; None where never visible"""
    def segment(a, b):
        """median length between the midpoints of joint sets a and b"""
        ok = (V[:, a + b] > min_visibility).all(1)
        if ok.sum() < 3:
            return None
        d = X[ok][:, a].mean(1) - X[ok][:, b].mean(1)
        return float(np.median(np.linalg.norm(d, axis=1)))

    def both_sides(left, right):
        got = [v for v in (segment([left[0]], [left[1]]), segment([right[0]], [right[1]])) if v]
        return float(np.mean(got)) if got else None

    seg = {"thigh": both_sides((23, 25), (24, 26)), "shin": both_sides((25, 27), (26, 28)),
           "torso": segment([11, 12], [23, 24]), "neck": segment([7, 8], [11, 12])}
    height = None if None in seg.values() else sum(seg.values()) + HEAD_AND_FOOT_M
    return height, seg


def scene_height(item):
    name, paths, min_visibility = item
    row = {"scene": name, "height_m": "", "camera_spread_m": "", "cameras": 0, "frames": 0,
           "note": ""}
    try:
        data = [read_landmarks(p) for p in paths]
        data = [d for d in data if len(d[0])]
        if not data:
            row["note"] = "no pose detected"
            return row
        X, V = np.concatenate([d[0] for d in data]), np.concatenate([d[1] for d in data])
        height, seg = estimate(X, V, min_visibility)
        per_camera = [h for h in (estimate(*d, min_visibility)[0] for d in data) if h]
        row.update(cameras=len(data), frames=len(X))
        if height is None:
            row["note"] = "not visible: " + " ".join(k for k, v in seg.items() if v is None)
            return row
        row["height_m"] = round(height, 3)
        if len(per_camera) > 1:
            row["camera_spread_m"] = round(max(per_camera) - min(per_camera), 3)
        row.update({f"{k}_m": round(v, 3) for k, v in seg.items()})
    except Exception as e:                              # one bad file must not stop a batch
        row["note"] = f"error: {type(e).__name__}: {e}"
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="JSON files and/or folders (searched recursively)")
    ap.add_argument("--pattern", default="*.landmarks-*.json", help="file pattern used in folders")
    ap.add_argument("--csv", help="write one row per scene")
    ap.add_argument("--jobs", type=int, help="parallel processes (default: all cores)")
    ap.add_argument("--min-visibility", type=float, default=0.5)
    a = ap.parse_args(argv)
    scenes = defaultdict(list)
    for item in a.inputs:
        p = Path(item)
        for f in sorted(p.rglob(a.pattern)) if p.is_dir() else [p]:
            scenes[scene_name(f)].append(str(f))
    if not scenes:
        sys.exit("no input files found")
    jobs = [(n, paths, a.min_visibility) for n, paths in sorted(scenes.items())]
    fields = ["scene", "height_m", "camera_spread_m", "cameras", "frames",
              "thigh_m", "shin_m", "torso_m", "neck_m", "note"]
    out = open(a.csv, "w", newline="") if a.csv else None
    writer = csv.DictWriter(out, fields, restval="") if out else None
    if writer:
        writer.writeheader()
    done = failed = 0
    with ProcessPoolExecutor(a.jobs) as pool:
        for row in pool.map(scene_height, jobs):
            done += 1
            failed += row["height_m"] == ""
            if writer:
                writer.writerow(row)
                if done % 100 == 0:
                    print(f"{done}/{len(jobs)} scenes", flush=True)
            else:
                value = f"{row['height_m']:.3f} m" if row["height_m"] != "" else row["note"]
                print(f"{Path(row['scene']).name}: {value}")
    if out:
        out.close()
        print(f"{done} scenes ({failed} without a height) -> {a.csv}")


if __name__ == "__main__":
    main()
