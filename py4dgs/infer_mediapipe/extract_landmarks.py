import argparse
import gc
import json
import os
import sys
import zipfile
from glob import glob
from time import time
from warnings import warn

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.components.containers.category import Category
from mediapipe.tasks.python.components.containers.landmark import Landmark, NormalizedLandmark
from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarker, HolisticLandmarkerResult, HolisticLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from pycocotools import mask as mu
from tqdm.auto import tqdm

_saved = os.dup(2)                      # keep a copy of the real stderr
sys.stderr = os.fdopen(_saved, "w")     # Python (tracebacks, tqdm) uses the copy
_log = os.open(".mediapipe.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
os.dup2(_log, 2)


def encode_mask(mask: np.ndarray):
    """mask: (H, W) of 0/1
    returns: run-length encoding (RLE) dict with keys "size" and "counts" and json-serializable values"""
    rle = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": rle["size"], "counts": rle["counts"].decode("ascii")}

def decode_rle(rle: dict):
    """rle: dict with keys "size" and "counts" """
    return mu.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})

def get_cap_props(cap):
    props_to_get = {'CAP_PROP_BACKEND': 42, 'CAP_PROP_BITRATE': 47, 'CAP_PROP_CODEC_EXTRADATA_INDEX': 68, 'CAP_PROP_CODEC_PIXEL_FORMAT': 46, 'CAP_PROP_CONVERT_RGB': 16, 'CAP_PROP_DTS_DELAY': 72, 'CAP_PROP_FORMAT': 8, 'CAP_PROP_FOURCC': 6, 'CAP_PROP_FPS': 5, 'CAP_PROP_FRAME_COUNT': 7, 'CAP_PROP_FRAME_HEIGHT': 4, 'CAP_PROP_FRAME_TYPE': 69, 'CAP_PROP_FRAME_WIDTH': 3, 'CAP_PROP_HW_ACCELERATION': 50, 'CAP_PROP_HW_ACCELERATION_USE_OPENCL': 52, 'CAP_PROP_LRF_HAS_KEY_FRAME': 67, 'CAP_PROP_N_THREADS': 70, 'CAP_PROP_ORIENTATION_AUTO': 49, 'CAP_PROP_ORIENTATION_META': 48, 'CAP_PROP_POS_AVI_RATIO': 2, 'CAP_PROP_POS_FRAMES': 1, 'CAP_PROP_POS_MSEC': 0, 'CAP_PROP_PTS': 71, 'CAP_PROP_SAR_DEN': 41, 'CAP_PROP_SAR_NUM': 40, 'CAP_PROP_STREAM_OPEN_TIME_USEC': 55}
    return {k: cap.get(v) for k,v in props_to_get.items()}

def parse_video_file(video_path: str):
    cap = cv2.VideoCapture(video_path)
    try:
        # cap_props = get_cap_props(cap)
        cap_props = None
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_index = 0
        while cap.isOpened():
            ok, bgr_frame = cap.read()
            if not ok:
                break
            # if fps >=119 and frame_index % 4 !=0:
            #     frame_index += 1
            #     continue
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = round((frame_index * 1000.0) / fps)
            frame_index += 1
            yield mp_image, timestamp_ms, fps, total, cap_props
    finally:
        cap.release()

def mp_result_to_dict(result: HolisticLandmarkerResult, timestamp_ms: int, size: dict, seg_thresh=0.5):
    dict_result = {
        "timestamp_ms": timestamp_ms,
        "size": size,
        "result": {
            k: [
                (x.__dict__ if isinstance(x, (Category, Landmark, NormalizedLandmark)) else x)
                for x in (v or [])
            ]
            for k, v in result.__dict__.items()
            if k not in ("segmentation_mask", )
        }
    }
    if result.segmentation_mask is not None:
        seg_mask = result.segmentation_mask.numpy_view() > seg_thresh
        dict_result["result"]["segmentation_mask"] = encode_mask(seg_mask.squeeze())
    return dict_result

def extract_mediapipe_results(video_path: str, options: HolisticLandmarkerOptions, bar=None, seg_thresh=0.5):
    results = []
    if not os.path.exists(video_path):
        warn(f"Video file not found: {video_path}")
        return results

    with HolisticLandmarker.create_from_options(options) as landmarker:
        for mp_image, timestamp_ms, fps, total, cap_props in parse_video_file(video_path):
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            results.append(mp_result_to_dict(result, timestamp_ms, {"height": mp_image.height, "width": mp_image.width}, seg_thresh=seg_thresh))

            if bar is not None and len(results) % 100 == 1:
                bar.set_description_str(f"[{len(results)}/{int(total or 0)} frames ({fps} fps)]=>" + (bar.desc or "").split("=>", 1)[-1])

    return results, cap_props

eyes_and_lips_contours = {
    "left_iris": [473, 474, 475, 476, 477, 474],
    "right_iris": [468, 469, 470, 471, 472, 469],
    "lower_lip_outer": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
    "upper_lip_outer": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291],
    "lower_lip_inner": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308],
    "upper_lip_inner": [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
    "left_eyelid_lower": [263, 249, 390, 373, 374, 380, 381, 382, 362],
    "left_eyelid_upper": [263, 466, 388, 387, 386, 385, 384, 398, 362],
    "left_eyebrow_lower": [276, 283, 282, 295, 285],
    "left_eyebrow_upper": [300, 293, 334, 296, 336],
    "right_eyelid_lower": [33, 7, 163, 144, 145, 153, 154, 155, 133],
    "right_eyelid_upper": [33, 246, 161, 160, 159, 158, 157, 173, 133],
    "right_eyebrow_lower": [46, 53, 52, 65, 55],
    "right_eyebrow_upper": [70, 63, 105, 66, 107],
    "face_boundary": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
}
nose_contours = {
    "nose_bridge": [168,   6, 197, 195,   5, 4,  1,  19,  94,  2],
    "nose_width": [294, 278, 344, 440, 275, 4, 45, 220, 115, 48, 64],
    "left_nostril": [ 60,  75,  59, 166,  79, 239, 238,  20],
    "right_nostril": [290, 305, 289, 392, 309, 459, 458, 250],
}

def get_video_description_from_path(video_path: str):
    return os.path.splitext(os.path.basename(video_path))[0]

METADATA = {
    # "description": None,
    "model": f"MediapipeHolisticLandmarker:{mp.__version__}",
    "model_url": "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
    "decode_seg_mask_rle": 'pycocotools.mask.decode({"size": seg_mask["size"], "counts": seg_mask["counts"].encode("ascii")}) # version: 2.0.11',
    "vertices": {
        "pose": [
            "nose",
            "left_eye_inner",
            "left_eye",
            "left_eye_outer",
            "right_eye_inner",
            "right_eye",
            "right_eye_outer",
            "left_ear",
            "right_ear",
            "mouth_left",
            "mouth_right",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_pinky",
            "right_pinky",
            "left_index",
            "right_index",
            "left_thumb",
            "right_thumb",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
            "left_heel",
            "right_heel",
            "left_foot_index",
            "right_foot_index",
        ],
        "hand": [
            "WRIST",
            "THUMB_CMC",
            "THUMB_MCP",
            "THUMB_IP",
            "THUMB_TIP",
            "INDEX_FINGER_MCP",
            "INDEX_FINGER_PIP",
            "INDEX_FINGER_DIP",
            "INDEX_FINGER_TIP",
            "MIDDLE_FINGER_MCP",
            "MIDDLE_FINGER_PIP",
            "MIDDLE_FINGER_DIP",
            "MIDDLE_FINGER_TIP",
            "RING_FINGER_MCP",
            "RING_FINGER_PIP",
            "RING_FINGER_DIP",
            "RING_FINGER_TIP",
            "PINKY_MCP",
            "PINKY_PIP",
            "PINKY_DIP",
            "PINKY_TIP",
        ]
    },
    "contours": {
        "face": {
            **eyes_and_lips_contours,
            **nose_contours,
        },
    }
}

def serialize_results(results, metadata, ndigits=5,):
    text = json.dumps({"metadata": metadata})[:-1] + ",\n\"frames\": [\n"
    for i, res in enumerate(results):
        text += json.dumps({
            "timestamp_ms": res["timestamp_ms"],
            **{
                k: [{
                        name: (round(value, ndigits) if isinstance(value, float) else value)
                        for name, value in x.items()
                        if value is not None
                    }
                    for x in v
                ]
                for k, v in res["result"].items()
                if k not in ("segmentation_mask", )
            },
            **({"segmentation_mask": res["result"]["segmentation_mask"]} if "segmentation_mask" in res["result"] else {})
            }) + ("," if i < len(results) - 1 else "") + "\n"
    text += "]}"
    return text

def get_frame_stats(path):
    base = os.path.basename(path).split(".")[0]
    with open(path, "r") as f:
        try:
            data = json.load(f)
        except json.decoder.JSONDecodeError as e:
            print(f"JSONDecodeError: {path}")
            print(f.read())
            # raise e
            return {"base": base}
    n_frames = len(data['frames'])
    duration = data['frames'][-1]['timestamp_ms']
    no_pose = len([f for f in data['frames'] if len(f['pose_landmarks'])==0])
    no_left_hand = len([f for f in data['frames'] if len(f['left_hand_landmarks'])==0])
    no_right_hand = len([f for f in data['frames'] if len(f['right_hand_landmarks'])==0])
    no_pose_world = len([f for f in data['frames'] if len(f['pose_world_landmarks'])==0])
    no_left_hand_world = len([f for f in data['frames'] if len(f['left_hand_world_landmarks'])==0])
    no_right_hand_world = len([f for f in data['frames'] if len(f['right_hand_world_landmarks'])==0])
    no_face = len([f for f in data['frames'] if len(f['face_landmarks'])==0])
    no_segm = len([f for f in data['frames'] if len(f.get('segmentation_mask', []))==0])
    size = os.path.getsize(path)
    return {
        "base": base,
        "n_frames": n_frames,
        "duration": duration,
        "size": size/n_frames,
        "no_right_hand": no_right_hand/n_frames,
        "no_right_hand_world": no_right_hand_world/n_frames,
        "no_left_hand": no_left_hand /n_frames,
        "no_left_hand_world": no_left_hand_world/n_frames,
        "no_face": no_face /n_frames,
        "no_segm": no_segm /n_frames,
        "no_pose": no_pose /n_frames,
        "no_pose_world": no_pose_world/n_frames,
    }

def save_frame_stats(json_paths, filename, output_dir="."):
    df = pd.DataFrame.from_records(map(get_frame_stats, tqdm(json_paths, desc="Extracting frame counts")))
    df = df.sort_values("base")
    df.to_csv(f"{output_dir}/{filename}.frame-count.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract pose vectors from videos")
    parser.add_argument("videos", type=str, help="glob pattern or path to videos to be processed")
    parser.add_argument("--archive", "-a", type=str, help="archive name")
    parser.add_argument("--output_dir", "-o", type=str, help="where to store each video's pose vector")
    parser.add_argument("--clean", "-c", action="store_true", help="remove individual json files after archiving")
    parser.add_argument("--threshold", "-t", type=float, default=0.5, help="minimum confidence threshold for face, hand, and pose detection")
    parser.add_argument("--seg_thresh", "-st", type=float, default=0.5, help="threshold for segmentation mask (0-1) to be considered foreground")
    parser.add_argument("--blendshapes", "-b", action="store_true", help="output face blendshapes")
    parser.add_argument("--segmentation", "-s", action="store_true", help="output pose segmentation masks")
    parser.add_argument("--model_path", "-m", type=str, default="holistic_landmarker.task", help="path to mediapipe holistic_landmarker.task model")

    args = parser.parse_args()
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model_path),
        running_mode=VisionTaskRunningMode.VIDEO,
        min_face_detection_confidence=args.threshold,
        min_pose_detection_confidence=args.threshold,
        min_hand_landmarks_confidence=args.threshold,
        output_face_blendshapes=args.blendshapes,
        output_pose_segmentation_masks=args.segmentation,
    )
    postfix = ".landmarks-mediapipe-v1m2p3-holistic"+("" if args.threshold == 0.5 else f"-minconf{args.threshold}".replace("0.", "0dot"))+".json"

    output_dir = args.output_dir or "./temp"
    os.makedirs(output_dir, exist_ok=True)

    with tqdm(sorted(glob(args.videos))) as bar:
        for v in bar:
            bar.set_description(f"Processing=>{os.path.basename(v)}...")
            base = os.path.splitext(os.path.basename(v))[0]
            output_file = os.path.join(output_dir, base+postfix)
            if os.path.exists(output_file) and os.path.getsize(output_file) > 6767:  # even the smallest file is 100s of KB so re do if too small
                continue

            dict_results, cap_props = extract_mediapipe_results(v, options, bar=bar, seg_thresh=args.seg_thresh)
            bar.set_postfix_str(f"{len(dict_results)} frames in {os.path.basename(v)}")
            # dict_results = [mp_result_to_dict(*x) for x in mp_results]
            # del mp_results
            gc.collect()
            with open(output_file, "w") as f:
                meta = {"size": dict_results[0]['size'], "description": get_video_description_from_path(v), "min_confidence": args.threshold, "segmentation_threshold": args.seg_thresh,  **METADATA, "cap_props": cap_props}
                text = serialize_results(dict_results, meta)
                if not text:
                    print(f"Failed to serialize results for '{v}'")
                    exit(1)
                f.write(text)
            del dict_results, text
            gc.collect()
    print(f"Extracted pose vectors from '{args.videos}' to '{output_dir}/*{postfix}'")

    os.makedirs("stats", exist_ok=True)
    save_frame_stats(glob(os.path.join(output_dir,"*"+postfix)), args.archive or "unspecified", output_dir="stats")

    if args.archive:
        files_to_archive = glob(os.path.join(output_dir,"*"+postfix))
        with zipfile.ZipFile(f"{output_dir}/{args.archive}.zip", "w") as zf:
            for vid in tqdm(files_to_archive, desc="Compressing"):
                zf.write(vid, arcname=os.path.basename(vid), compress_type=zipfile.ZIP_DEFLATED)
        print(f"Compressed '{output_dir}/*{postfix}' to '{output_dir}/{args.archive}.zip'")

        if args.clean:
            for file in files_to_archive:
                os.remove(file)
            print("Removed individual json files after archiving")
