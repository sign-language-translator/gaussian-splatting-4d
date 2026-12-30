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

## 3D landmarks file
`out/<scene>.skeleton3d.json`, laid out like the input files:
`metadata` (contours, landmark names, cameras with position, direction vectors,
K/R/t and pyramid mesh, person height) and `frames` with
`pose/left_hand/right_hand/face_world_landmarks` in metres, one shared world
frame (Y up). An empty list means the part could not be supported in that frame.
Face holds only the contour points; `metadata.vertices.face` gives their
original MediaPipe ids and the contour indices are renumbered to match.

Hands (`mp4dgs_hand.py`) are a model of a real hand fitted over the whole run
of frames: rigid palm, fixed bone lengths, fingers bending in one plane within
human joint limits. Noise that would break these rules cannot appear.
`--hand-smoothing` (default 1): higher is steadier, lower keeps more quick
motion.

Face: head movement is smoothed like the body; outline, nose, brows and eyes are
smoothed strongly relative to the head (blinks are lost); lips less.
`--lip-threshold` (default 3): lower keeps more lip motion.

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
