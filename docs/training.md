# Training GenFusion360

## Data Preparation

See [training data sources](datasets.md) for dataset links and configuration names. After [installation](../README.md#install), run the commands below from the repository root.

This example uses the Allensville scene from Gibson Tiny. Each panorama has three matching files under `gibson_tiny/Allensville/pano/`.

```text
rgb/point_p000001_view_equirectangular_domain_rgb.png
mist/point_p000001_view_equirectangular_domain_mist.png
points/point_p000001.json
```

Run the [Gibson preprocessing script](../tools/prepare_gibson.py) to build the covisibility graph and training groups. Omit `--scene Allensville` to process all scenes in the input directory.

```bash
python tools/prepare_gibson.py /path/to/gibson_tiny --scene Allensville -o outputs/gibson
```

1. **Prepare depth and poses.** Divide each 16-bit mist value by 512 to obtain radial distance in meters. Convert Gibson's `camera_rt_matrix` to OpenCV camera-to-world coordinates with `c2w = camera_rt_matrix @ diag(1, -1, -1, 1)`. Save full-resolution training ranges as `.npy` files, masking the top and bottom 20°.
2. **Compute covisibility.** For camera centers within 5 m of each other, reproject valid points from panorama A into B using 256 × 128 range maps. Use ranges between 0.05 and 20 m and require at least three valid neighbors for bilinear sampling. The A → B score is the fraction of valid A pixels whose projected range differs from B's sampled range by less than 10%. Keep the smaller of the two directional scores. `outputs/gibson/Allensville/covisibility.npz` stores the ordered `view_ids` and symmetric `scores` matrix. Pairs beyond 5 m have `NaN` scores.
3. **Group views.** Starting from each panorama, greedily add the view with the highest minimum score against the group. Keep groups of 3–5 views with every pair scoring at least 0.45. Allensville yields 7 groups from 26 panoramas, including the group `p000001`, `p000026`, `p000002`.

Each line of `outputs/gibson/train.jsonl` contains one group. The trainer samples inputs and targets from its `views` array. For text-conditioned generation, add a `caption` to each record or to individual views. Without a group caption, the generator uses the middle input view's caption, which defaults to an empty string.

## Training

[Set up the 14B weights](inference.md#14b) before training. The commands below use the default [training configs](../configs). Use a full training split for longer runs.

### Stage 1 · Reconstruction

Fine-tune the geometry model, then freeze it and train the Gaussian head. The final step saves both components in `outputs/gaussians/global3dgs.safetensors`.

```bash
python train.py geometry --data outputs/gibson/train.jsonl -o outputs/geometry
python train.py gaussians --data outputs/gibson/train.jsonl -o outputs/gaussians --fresh \
  --geometry outputs/geometry/geometry_0039000.safetensors
```

### Stage 2 · Generation

Freeze the geometry model and Gaussian head to render training conditions. Train the LoRA adapter and new input projection weights on Wan2.1.

```bash
python train.py generator --data outputs/gibson/train.jsonl -o outputs/generator --fresh --steps 12000 \
  --global3dgs outputs/gaussians/global3dgs.safetensors
```
