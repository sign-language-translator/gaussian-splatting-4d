# mp4dgs: 4D Gaussian Splatting initialiser from MediaPipe Holistic

One landmarks JSON per camera in; cameras, person hull and coloured point clouds
per timestamp out.

    pip install numpy scipy opencv-python matplotlib pycocotools
    python mp4dgs.py --inputs front.json front-low.json left-high.json right.json \
                     --videos front.mp4 front-low.mp4 left-high.mp4 right.mp4 --out out
    python mp4dgs_viz.py out          # out/viz/viewer.html (timestamp slider) + camera layout

## What uses what
- Time alignment, cameras, hull: landmark JSONs only (landmarks and seg masks).
- Videos: only point colours and the exported training images. Optional.
- One camera set per scene, solved over the whole clip; every hull uses it.

## Pipeline
1. Fix left/right label flips, down-weight glitched landmarks.
2. Align clocks (at most `--max-offset-frames`, default 5).
3. Resample every camera on one timeline. Dropouts longer than
   `--max-gap-frames` (default 3) are not interpolated; a timestamp seen by fewer
   than two cameras is skipped and listed in `scene.json`.
4. Solve one camera set jointly over all timestamps (up to `--calib-frames`,
   default 200). The rough position is read from the underscore separated part of
   the file name or metadata description, e.g. `alarm_scene254_front-low`
   (left/right = the person's). That part is also the camera's name.
5. Triangulate joints, carve the hull from the masks, colour it.

## Draw the skeleton on a video
    python mp4dgs_overlay.py SCENE.skeleton3d.json VIDEO.mp4
    python mp4dgs_overlay.py VIDEO.landmarks.json VIDEO.mp4   # input image landmarks as they are
Options: `--speed`, `--stride`, `--start/--end`, `--crop x0 y0 x1 y1`,
`--follow left-hand|right-hand|hands|face`, `--grid COLS[xROWS]` (a picture),
`--parts`, `--height`, `--camera`, `-o`. See `--help`.

## Height only, for many scenes
    python mp4dgs_height.py DATA_DIR --csv heights.csv     # JSONs only, numpy only
Average the values per person, then run that person's scenes with
`--scale-height <value>`.

## Options you may need
    --focal-px 1600                       known focal, same for all
    --focal-px front=1600 right=1900      known focal per camera
    --per-camera-focal                    estimate each (weak, see Limits)
    --scale-height 1.70                   metric scale (also --scale-cam-dist, --scale-segment)
    --weights '{"knee":0.2}'              per-landmark weights
    --up auto|combined|feet|shins|torso|camera
                                          gravity direction; combined weighs all
                                          cues by visibility and fit
    --save-images                         also write video frames and masks as jpg/png
                                          (off by default: large, and re-extractable)
    --diagnostics                         noise over time, debug arrays, body part
                                          labels, face points, extra figures
    --voxel 0.006                         hull grid in metres (0.012 is much faster)
    --camera-motion moving                reserved, not implemented

## Outputs
    out/scene.json          cameras, scale, up direction, noise statistics, frame list
    out/frames/frame_N.json joints, reprojection error, flags
    out/frames/frame_N.npz  hull points, normals, colours, body part, masks
    out/frames/frame_N.ply  coloured points (Gaussian initialisation)
    out/colmap/             cameras.txt images.txt points3D.txt (images/ masks/ with --save-images)
    out/dataset/            only with --save-images and --videos

## 3D landmarks file
`out/<scene>.skeleton3d.json`, laid out like the input files:
`metadata` (contours, landmark names, cameras with position, direction vectors,
K/R/t and pyramid mesh, person height) and `frames` with
`pose/left_hand/right_hand/face_world_landmarks` in metres, one shared world
frame (Y up). An empty list means the part could not be supported in that frame.
Face holds only the contour points; `metadata.vertices.face` gives their
original MediaPipe ids and the contour indices are renumbered to match.

Arms: the pipeline smooths the skeleton, which would flatten shakes faster than
a few per second, so this file follows elbows and wrists where they leave the
smoothed path by more than `--arm-shake-cm` (default 1.5; 100 turns this off). `out/frames/*.json` keep the plain smoothed values.

Hands (`mp4dgs_hand.py`) are fitted over the whole run of frames. Bone lengths
are measured for each hand of each person and then held fixed, long fingers bend
in one plane each, the ring and little finger side of the palm can cup, and
joints stay within human ranges. Unusual angles cost a little, so they show up
only when the cameras consistently support them (`FREE_*` and `LOW`/`HIGH` in
the module).
`--hand-smoothing` (default 1): higher is steadier, lower keeps more quick
motion.

Face: the person's proportions come from the clip. Head movement is smoothed
like the body. Relative to the head, nose and outline are smoothed hard, brows
firmly, eyelids and irises lightly, and lips follow clear movements
(`--face-threshold`, default 3: lower keeps more lip motion and jitter).

A frame is left empty when no camera detects the part or the cameras disagree.
Dropouts of up to `--max-gap-frames` (3) in one camera are interpolated.

## Limits
- Camera angles are good to a few degrees, not to calibration accuracy.
- Focal length is weakly determined by landmarks. By default all cameras are
  assumed to have the same field of view along the long image side. If they use
  different lenses or zoom, pass `--focal-px`.
- Scale comes from MediaPipe's body prior unless you give a measurement.
- The hull is slightly fatter than the person and is meant for initialisation.

## Tests (synthetic body with known cameras)
    python tests/test_synthetic.py 30          # identical cameras
    python tests/test_synthetic.py 45 0 mixed  # mixed resolution, fps, offsets, dropouts
    python tests/test_hand.py                  # hand fit against a known moving hand

## Sample Commands

```bash
python mp4dgs.py --inputs ../../data/mediapipe/SCENE151_*.landmarks-mediapipe-v1m2p3-holistic.json \
--videos ../../data/videos/SCENE151_*.mp4 --out ../../out/SCENE151 --up combined --hull-every 5
```

    cameras: ['front', 'front-low', 'left', 'right-high']
    clock offsets (ms): [0.0, 86.0, 68.0, 46.0]
    [   0.6s] calibrating cameras; 79 synchronised timestamps available
    [   0.7s] initial camera search 1/16
    ...
    [  15.5s] initial camera search 16/16
    [  18.0s] joint solve over 79 timestamps (pass 1 of 2)
    [  27.1s] joint solve, pass 2 of 2 (with per camera landmark reliability)
    [  35.1s] triangulating joints
    [  35.7s] triangulated 20/79
    [  36.0s] triangulated 40/79
    [  36.3s] triangulated 60/79
    [  36.6s] building hulls and writing outputs
    [  39.3s] hull/output 10/79
    ...
    [  43.4s] hull/output 70/79
    [  43.6s] fitting 3D hands and face
    [  43.7s] left hand: per frame fit, pass 1 of 3
    [  44.5s] left hand: per frame fit, pass 2 of 3
    [  45.3s] left hand: per frame fit, pass 3 of 3
    [  46.1s] left hand: anatomical fit over time
    [  49.9s] right hand: per frame fit, pass 1 of 3
    [  50.9s] right hand: per frame fit, pass 2 of 3
    [  51.6s] right hand: per frame fit, pass 3 of 3
    [  52.4s] right hand: anatomical fit over time
    [  56.4s] face 0/79
    ...
    [  56.8s] face 60/79
    [  57.1s] done

    cam             azim    elev    roll  dist m   focal  reproj px
    front            0.0    13.3     1.5    3.31    1991        7.0
    front-low       -2.3   -17.8     0.3    2.17     664        2.7
    left            40.2    14.3     2.3    2.57    1991        7.3
    right-high     -35.0    30.3    -3.6    2.84    1991        6.0

    person height: 1.60 m standing (from limb lengths)
    hull height:   1.66 m median, 1.66-1.66 m over time
    scale: mediapipe world landmarks (anthropometric prior, expect 5-15% error)
    up: combined: torso 24%, feet 29%, shins 36%, camera 11%
    calibration: 12/16 starts reach the best solution, rotation spread 1.6 deg
    silhouette_tangency_px_median: 1.23
    3D landmarks: ..\..\out\SCENE151\SCENE151.skeleton3d.json
    frames with body 79, left hand 76, right hand 70, face 79 (of 79)
    outputs in ../../out/SCENE151

```bash
python mp4dgs_viz.py ../../out/SCENE151/
```

```bash
python mp4dgs_overlay.py SCENE.skeleton3d.json VIDEO.mp4 \
    -o out/ --stride 3 --follow right-hand --grid 6 
```

| Option | What it does |
|---|---|
| `--stride 3` | Updates the picture only every 3rd frame; same duration |
| `--speed 0.25` / `2` | 4× slower / 2× faster |
| `--start 1.6 --end 2.0` | Only that time range, in seconds |
| `--crop x0 y0 x1 y1` | Fixed corners, in pixels or as fractions from 0 to 1 |
| `--follow right-hand` | Crop that tracks it; also `left-hand`, `hands`, `face` |
| `--grid 6` | A single picture, 6 columns, using every `--stride`th frame |
| `--grid 4x3` | A single picture with 12 frames spread over the range |
| `--parts right_hand face` | Draws only those parts |
