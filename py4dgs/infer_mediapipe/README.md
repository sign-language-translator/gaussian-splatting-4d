# Mediapipe Holistic: extract World and Image Landmarks and Segmentation masks

Process a batch of videos with mediapipe holistic landmarker and save the results as JSON files.

    usage: extract_landmarks.py [-h] [--archive ARCHIVE] [--output_dir OUTPUT_DIR] [--clean] [--threshold THRESHOLD]
                                [--seg_thresh SEG_THRESH] [--blendshapes] [--segmentation] [--model_path MODEL_PATH]
                                videos

    Extract pose vectors from videos

    positional arguments:
    videos                glob pattern or path to videos to be processed

    options:
    -h, --help            show this help message and exit
    --archive, -a ARCHIVE
                            archive name
    --output_dir, -o OUTPUT_DIR
                            where to store each video's pose vector
    --clean, -c           remove individual json files after archiving
    --threshold, -t THRESHOLD
                            minimum confidence threshold for face, hand, and pose detection
    --seg_thresh, -st SEG_THRESH
                            threshold for segmentation mask (0-1) to be considered foreground
    --blendshapes, -b     output face blendshapes
    --segmentation, -s    output pose segmentation masks
    --model_path, -m MODEL_PATH
                            path to mediapipe holistic_landmarker.task model

Visualize a selected output JSON file with 3D world landmarks and 2D image landmarks with segmentation mask overlay.

    usage: visualize_landmarks.py [-h] [-o OUTPUT_DIR] [-i] [-w] [-b] json_path

    Create landmark visualization GIFs from a MediaPipe holistic JSON.

    positional arguments:
    json_path             Path to the mediapipe holistic landmarks JSON file

    options:
    -h, --help            show this help message and exit
    -o, --output-dir OUTPUT_DIR
                            Directory to save GIFs in (default: .)
    -i, --no-image        Skip the 2D image-landmarks GIF (created by default)
    -w, --no-world        Skip the 3D world-landmarks GIF (created by default)
    -b, --blend           Also create the face blendshapes GIF (skipped by default)

## Sample usage:

```bash
python extract_landmarks.py "../../data/videos/*.mp4" -o ../../out/mp_extract -m ../../data/holistic_landmarker.task -s
```
notice the double quotes around the video pattern with wildcards

```bash
python visualize_landmarks.py ../../out/mp_extract/left-high.landmarks-mediapipe-v1m2p3-holistic.json -o ../../out/mp_extract/
```