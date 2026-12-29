# MediaPipe Holistic: Cameras, person hull and point clouds for 4DGS initialisation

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
    --no-dataset                          do not write out/dataset (training images,
                                          masks, transforms.json with time)
    --diagnostics                         noise over time, debug arrays, body part
                                          labels, face points, extra figures
    --voxel 0.006                         hull grid in metres (0.012 is much faster)
    --camera-motion moving                reserved, not implemented

## Outputs
    out/scene.json          cameras, scale, up direction, noise statistics, frame list
    out/frames/frame_N.json joints, reprojection error, flags
    out/frames/frame_N.npz  hull points, normals, colours, body part, masks
    out/frames/frame_N.ply  coloured points (Gaussian initialisation)
    out/colmap/             cameras.txt images.txt points3D.txt images/ masks/ (first time)
    out/dataset/            images, masks, transforms.json (needs --videos)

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

## Sample Execution

```bash
python mp4dgs.py --inputs ../../data/mediapipe/scene205_*.landmarks-mediapipe-v1m2p3-holistic.json \
                 --videos ../../data/videos/scene205_*.mp4 \
                 --out    ../../out/scene205 --up combined --hull-every 5
```
    cameras: ['front', 'front-low', 'left-high', 'right']
    clock offsets (ms): [0.0, 0.0, -12.0, 30.0]
    [   0.3s] calibrating cameras; 64 synchronised timestamps available
    [   0.4s] initial camera search 1/16
    ...
    [  11.8s] initial camera search 16/16
    [  14.0s] joint solve over 64 timestamps (pass 1 of 2)
    [  19.1s] joint solve, pass 2 of 2 (with per camera landmark reliability)
    [  23.3s] triangulating joints
    [  23.7s] triangulated 20/64
    [  24.0s] triangulated 40/64
    [  24.5s] triangulated 60/64
    [  24.5s] building hulls and writing outputs
    [  32.8s] hull/output 10/64
    ...
    [  68.0s] hull/output 60/64

    cam             azim    elev    roll  dist m   focal  reproj px
    front            0.0    17.8     2.8    2.04    1743        4.1
    front-low       -7.0   -26.1    -0.7    1.88    1743        6.1
    left-high       28.5    44.7     4.5    1.91    1743        3.4
    right          -54.3     8.0     1.7    2.04    1743        7.5

    person height: 1.62 m standing (from limb lengths)
    hull height:   1.73 m median, 1.72-1.73 m over time
    scale: mediapipe world landmarks (anthropometric prior, expect 5-15% error)
    up: combined: torso 23%, feet 20%, shins 48%, camera 10%
    calibration: 13/16 starts reach the best solution, rotation spread 1.0 deg
    silhouette_tangency_px_median: 1.12
    outputs in ../../out/scene205

```bash
python mp4dgs_viz.py ../../out/scene205/
```
    overlay, part, noise and temporal figures need mp4dgs.py --diagnostics
    wrote ..\..\out\scene205\viz