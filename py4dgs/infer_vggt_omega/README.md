# Infer VGGT Omega on multiple timestamps of Multi-camera videos

## Sample Commands

```bash
python extract_cameras_depth.py --checkpoint ../../../vggt_omega_1b_512.pt --vggt-repo ../../../vggt-omega/ --videos "../../data/videos/*.mp4" --scene-regex "(?P<scene>.+)_(?P<camera>front-low|front|left-high|left|right-high|right)" --reference-camera front --num-timestamps 8 --output-dir ../../data/vggt/
```

```bash
 --gpus 0 1
```

```bash
 --archive ../../out/collection.features-vggt-omega-1b-512-t8-safetensors.zip --delete-originals
```

```bash
 --timestamp-fractions 0 0.25 0.5 1 --timestamps-in-name
```
