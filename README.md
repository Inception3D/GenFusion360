<p align="center">
  <img src="docs/media/genfusion360.svg" width="320" alt="GenFusion360">
</p>

<h1 align="center">Imagine a World with an Evolving Panoramic&nbsp;Memory</h1>

<p align="center">
  <a href="https://sibo2rr.github.io/GenFusion360/"><img src="https://img.shields.io/badge/Project%20Page-2b6cb0?style=flat-square" alt="Project Page"></a>
  <a href="https://arxiv.org/pdf/2612.47188"><img src="https://img.shields.io/badge/arXiv-2612.47188-b31b1b?style=flat-square" alt="arXiv 2612.47188"></a>
  <a href="#weights"><img src="https://img.shields.io/badge/Weights-ff9d00?style=flat-square" alt="Weights"></a>
</p>

<p align="center">
  <a href="https://sibowu.com/">Sibo Wu</a><sup>1</sup>,
  <a href="https://hbb1.github.io/">Binbin Huang</a><sup>2</sup>,
  <a href="https://shenhanqian.github.io/">Shenhan Qian</a><sup>3</sup>,
  <a href="https://gaohchen.github.io/">Huachen Gao</a><sup>1</sup>,
  <a href="https://apchenstu.github.io/">Anpei Chen</a><sup>1</sup>
  <br>
  <sup>1</sup>Westlake University &nbsp;·&nbsp; <sup>2</sup>The University of Hong Kong &nbsp;·&nbsp; <sup>3</sup>Technical University of Munich
</p>

**GenFusion360** turns a few photos into an explorable 3D Gaussian scene. As new photos arrive, it revises existing panoramas and adds new viewpoints.

<p align="center">
  <img src="docs/media/genfusion360_teaser.webp" width="100%" alt="GenFusion360 builds panoramic memory from photos, updates it with new views, and reconstructs an explorable 3D Gaussian scene.">
</p>

## Install

Linux · Python 3.12 · CUDA 12.4 with `nvcc` · C++ compiler · BF16-capable GPU

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt "huggingface_hub>=0.34,<1"
```

## Weights

| Model | Stage | Checkpoint | Status |
| --- | --- | --- | --- |
| Global 3DGS | reconstruction | [`global3dgs.safetensors`]() | Available |
| GenFusion360-14B | generation | [`generator.safetensors`]() | Available |
| GenFusion360-5B | generation | [`generator-5b.safetensors`]() | Available |

## Quick start

[Set up the 14B weights](docs/inference.md#14b), then run the [example](examples/scannetpp) with nine photos and a text prompt. GenFusion360 estimates the cameras automatically.

```bash
python infer.py run examples/scannetpp/scene.json --mode sparse -o outputs/demo
```

Find both panoramas and `scene.ply` in `outputs/demo/`.

## Training

See [training data sources](docs/datasets.md) for dataset links. To run the example, [prepare Gibson](docs/training.md#data-preparation) and [set up the 14B weights](docs/inference.md#14b).

### Stage 1 · Reconstruction

Fine-tune the geometry model, then freeze it to train the Global 3DGS head.

```bash
python train.py geometry --data outputs/gibson/train.jsonl -o outputs/geometry
python train.py gaussians --data outputs/gibson/train.jsonl -o outputs/gaussians --fresh \
  --geometry outputs/geometry/geometry_0039000.safetensors
```

### Stage 2 · Generation

Freeze Global 3DGS and train a new GenFusion360-14B adapter on Wan2.1.

```bash
python train.py generator --data outputs/gibson/train.jsonl -o outputs/generator --fresh --steps 12000 \
  --global3dgs outputs/gaussians/global3dgs.safetensors
```

## Acknowledgements

We thank the authors of [DVLT](https://github.com/nv-tlabs/dvlt), [gsplat](https://github.com/nerfstudio-project/gsplat), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) and [VGGT-Diff](https://github.com/chenkangjie1123/VGGT-Diff) for sharing their code.

The [MIT License](LICENSE) covers original GenFusion360 code only. Third-party components retain their [own licenses](licenses/), including the [VGGT-Diff text encoder](licenses/Wan-text-encoder.txt). Model weights are licensed separately.

## Citation

```bibtex
@misc{wu2026imagineworldevolvingpanoramic,
  title         = {Imagine a World with an Evolving Panoramic Memory},
  author        = {Sibo Wu and Binbin Huang and Shenhan Qian and Huachen Gao and Anpei Chen},
  year          = {2026},
  eprint        = {2612.47188},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.47188}
}
```
