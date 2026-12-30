# Inference

Run from the repository root after [installation](../README.md#install). Put [your photos](scenes.md) in `my_photos/`. Save the [Global 3DGS checkpoint](../README.md#weights) as `checkpoints/global3dgs.safetensors`. This is the only file needed for [reconstruction only](#reconstruction-only).

## 14B

Save the [14B checkpoint](../README.md#weights) as `checkpoints/generator.safetensors`. Memory, sparse and trajectory generation all use this 12,000-step checkpoint.

```bash
hf download Wan-AI/Wan2.1-I2V-14B-480P \
  --include "diffusion_pytorch_model*.safetensors*" "Wan2.1_VAE.pth" \
            "models_t5_umt5-xxl-enc-bf16.pth" "google/umt5-xxl/*" \
  --local-dir checkpoints/Wan2.1-I2V-14B-480P

python infer.py run my_photos --model 14b --offload 28 --prompt "A living room with a blue sofa." -o outputs/round0
```

A run with four input photos, two target panoramas and 28 blocks offloaded used about 13 GiB of GPU memory in PyTorch. Allow at least 30 GiB of host memory for loading the backbone, plus space for the adapter and framework.

## 5B

Save the [5B checkpoint](../README.md#weights) as `checkpoints/generator-5b.safetensors`.

```bash
hf download Wan-AI/Wan2.2-TI2V-5B \
  --include "Wan2.2_VAE.pth" \
  --local-dir checkpoints/Wan2.2-TI2V-5B

python infer.py run my_photos --model 5b -o outputs/round0-5b
```

Use a height divisible by 32. Add `--offload 20` to keep 20 of the 30 transformer blocks on CPU.

## Outputs

By default, both models generate up to two 960 × 480 panoramas and a Gaussian scene. Use `predictions.json` for the generated cameras and `memory.json` for [updates](scenes.md#updating-memory). To update the 5B scene, put additional photos in `new_photos/` and run

```bash
python infer.py run new_photos --model 5b --memory outputs/round0-5b -o outputs/round1-5b
```

Use `--wan DIR` for an existing Wan installation. Omit `--offload` to keep the generator on GPU.

## Reconstruction only

```bash
python infer.py reconstruct my_photos -o outputs/reconstruction
```

Open `outputs/reconstruction/scene.ply` in a Gaussian splatting viewer. For a CPU smoke test, append `--device cpu --side 112 --anchors 2048`.

## Separate stages

```bash
python infer.py prepare my_photos --mode sparse -o outputs/guide
python infer.py generate outputs/guide/condition.npz --model 5b -o outputs/views
python infer.py reconstruct outputs/views/predictions.json --mode sparse -o outputs/final
```

Keep `cameras.json` alongside `condition.npz`. To reuse the guidance with 14B, replace `--model 5b` with `--model 14b --offload 28`.

## Text prompts

The [Quick start](../README.md#quick-start) reads the scene description from `caption` in [scene.json](../examples/scannetpp/scene.json). Use `--prompt` to override it or provide a description for a folder of photos. If both are omitted, generation uses an empty prompt.

```bash
python infer.py generate outputs/guide/condition.npz --offload 28 \
  --prompt "A bedroom with a wooden floor and curtains." -o outputs/captioned
```

For 5B, download the same text files from `Wan-AI/Wan2.2-TI2V-5B` into `checkpoints/Wan2.2-TI2V-5B` and add `--model 5b`. Use `--tokenizer DIR` for a local tokenizer.
