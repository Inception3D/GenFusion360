# Images and cameras

[Quick start](../README.md#quick-start) · [Training data](training.md#data-preparation)

## From photos to a scene

```bash
python infer.py reconstruct my_photos -o outputs/reconstruction
python infer.py run my_photos --views 2 --offload 28 -o outputs/round0
```

The loader sorts JPEG, PNG and WebP files by name. Use overlapping images from a static scene. Without calibration the model estimates all cameras jointly. Automatic targets start at the first camera and spread across the observed camera centers. Camera estimates have an arbitrary global scale. A single image or a camera rotating in place cannot determine metric scale.

For a known camera path, pass a JSON file. Image and depth paths are relative to that file. This example illustrates the format for a 640 × 480 input.

```json
{
  "observations": [
    {
      "image": "images/photo.png",
      "K": [[400, 0, 320], [0, 400, 240], [0, 0, 1]],
      "c2w": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    }
  ],
  "targets": [
    [[1, 0, 0, 0.2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
  ],
  "caption": "A living room with a blue sofa and a wall-mounted TV."
}
```

- `caption` supplies the [text prompt](inference.md#text-prompts) for generation.
- `c2w` maps camera coordinates to a shared world frame. Use OpenCV axes with x right, y down and z forward. Supply a rigid 4 × 4 matrix, with translation in meters for calibrated data.
- `K` is the pinhole calibration in pixels after applying EXIF orientation. Use undistorted images. Provide both `K` and `c2w` for all photos or omit both for joint estimation.
- A panorama uses `"projection": "erp"` and omits `K`. Supply a full 2:1 equirectangular image. Its center faces +z and longitude increases to the right.
- A bare target pose denotes a panorama. A perspective target uses `{"K": ..., "c2w": ...}` with `K` in the output canvas coordinates, 960 × 480 by default. Target RGB is ignored at inference. Training targets include an `image` path.
- `--height H` sets a `2H × H` generation canvas. Use a multiple of 16 for 14B or 32 for 5B, with H ≥ 32. Perspective inputs are center-cropped to fit. The geometry network has an independent `--side` setting, normally 504.
- The generator accepts up to **20 views in total**, including source photos, memory images and targets. Direct `reconstruct` does not invoke the generator.

## Inference modes

| `--mode` | Input and output | Reconstruction settings |
| --- | --- | --- |
| `memory` (default) | Photos to panoramas, then revisions or expansion | 262,144 anchors, observation visibility masks, 1% high-uncertainty filtering |
| `sparse` | Perspective or panoramic inputs and targets | 131,072 anchors for guidance, 262,144 for the final scene |
| `trajectory` | One panorama and explicit panoramic target poses | Unit scene scale |

For the sparse protocol, final panoramic reconstruction follows the experiment's JPEG quality 95 round trip. Generated PNGs stay lossless on disk. A mixed set of source projections can be reconstructed with supplied cameras. The sparse generation path skips raster guidance for a mixed source set, as during training.

To use a saved trajectory condition archive from the paper, specify `--mode trajectory` when generating. An archive produced by `prepare` already records its mode. The release can also render new trajectory conditions from a calibrated panorama. For a relative command, compute the absolute target as `source_c2w @ command`.

## Updating memory

After [creating the first scene](#from-photos-to-a-scene), supply new photographs in `new_photos/` or a scene JSON file. Calibrated updates must share the old world frame. For unposed updates, the geometry model estimates all photo poses again and moves each panorama with its nearest historical photo.

```bash
python infer.py prepare new_photos --memory outputs/round0 \
  --select 0 -o outputs/revision
python infer.py generate outputs/revision/condition.npz -o outputs/round1 --offload 28
python infer.py reconstruct outputs/round1/predictions.json -o outputs/round1
```

Real photographs determine geometry. Selected previous panoramas and the new photographs supply visual context. The generator revises selected panoramas in ascending index order, then creates any additional targets. Omit `--select` to revise all panoramas.

To expand without a new photo, set `"observations": []` and provide new target poses. All retained panoramas supply visual context in this case. The original photos still determine geometry. Count both source and target slots toward the 20-view budget, even when a camera appears in both.

The PNG filenames count predictions made in the current round. **Use `memory.json` for stable panorama indices.** Its `targets` list keeps unselected entries in place and appends new cameras. The files reference earlier images by relative path. Preserve the original photos and the output directories together.
