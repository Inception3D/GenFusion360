# Test on the paper benchmarks

Run from the repository root with the original datasets and the frozen benchmark bundle. See `python test/inference.py --help` for the directory layout. Install the [scoring dependencies](metrics.py) in the [main environment](../README.md#install).

Table 1 used Python 3.11 and PyTorch 2.3.1+cu121 for sparse inference. PyTorch 2.5.1 changes the rendered inputs to the generator and can shift the scores. Create a separate environment for this step, keeping the main environment active for scoring.

```bash
python3.11 -m venv .venv-table1
export SPARSE_PYTHON="$PWD/.venv-table1/bin/python"
"$SPARSE_PYTHON" -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
"$SPARSE_PYTHON" -m pip install gsplat==1.5.3 ninja "einops>=0.8,<1" numpy==2.2.6 opencv-python-headless==4.12.0.88 Pillow PyYAML safetensors
```

Check one Replica scene from the repository root.

```bash
export DATA=/path/to/datasets
export BENCH=/path/to/benchmarks
"$SPARSE_PYTHON" test/inference.py sparse --dataset replica --views 3 --scene scan1 --data "$DATA" --benchmarks "$BENCH" --offload 0
python test/metrics.py sparse --dataset replica --views 3 --scene scan1 --data "$DATA" --benchmarks "$BENCH"
```

The sparse check uses the 14B paper model with 50 steps and CFG 2. Increase `--offload` on GPUs with less memory. Use the main environment for both inference and scoring on panoramic geometry and novel view synthesis.
