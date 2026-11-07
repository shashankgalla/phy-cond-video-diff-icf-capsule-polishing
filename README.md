# Physics-conditioned video diffusion for ICF capsule polishing

Training and evaluation code for *Physics-Conditioned Video Diffusion with Kinematic Priors for Fusion Capsule Polishing* (NeurIPS 2026): a Stable Video Diffusion (SVD-xt) backbone fine-tuned with LoRA and conditioned on scalar physics parameters (polishing speed and slip), with two kinematic losses supervising the generated motion.

## Layout

| Path | What's there |
|------|------|
| `src/` | `train.py`, `generate.py`, `model.py`, `dataset.py`, losses |
| `scripts/ablations/` | Per-ablation training wrappers + `run_expt.sh` |
| `scripts/eval/` | Evaluation CLI: model eval, slip sweep, perceptual metrics |
| `experiment_suites/` | Queue scripts for the paper's experiment runs, plus split CSVs |
| `final_trained_models/` | Released checkpoints (LoRA weights + physics encoder) |
| `r1_longT_experiments/` | Long-horizon (stride-10) training chain from the paper's supplement |
| `slip_analysis/method_b_centroid_tracking/` | Tracking-based slip evaluation |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # pick your CUDA version
pip install -r requirements.txt
accelerate config  # or use configs/accelerate_config*.yaml
```

The SVD-xt base model is downloaded from Hugging Face (`stabilityai/stable-video-diffusion-img2vid-xt`) unless you mirror it locally at `models/stable-video-diffusion-img2vid-xt`.

## Data

Place your `metadata.csv` and split files under `data/` (schema in `data/README.txt` and `src/dataset.py`). For the synthetic regime, see `data_synthetic_q4/README.txt`. Split CSVs under `experiment_suites/*/split_data` use relative paths, resolved from wherever you point `METADATA_CSV`.

## Training

```bash
export METADATA_CSV="$PWD/data/metadata.csv"
bash scripts/run_expt.sh MY_EXPERIMENT --epochs 100
```

This runs the full pipeline (splits, train, eval, slip metrics) and writes to `checkpoints/MY_EXPERIMENT/`.

Shortcuts for the paper's ablations:

```bash
bash scripts/ablations/A1_both.sh
bash scripts/ablations/A2_film.sh
```

Long-horizon (stride-10) training chain:

```bash
bash r1_longT_experiments/run_chain.sh
```

`docs/EXPERIMENTS.md` maps every folder in `final_trained_models/` to the script or suite that produced it.

## Reproducing the paper's queued runs

- Full-scale ablations (100 epochs): `experiment_suites/A1_fullscale_100ep_20260425/scripts/queue_gpu*.sh`
- Real leave-one-speed-out: `experiment_suites/A1_loso_100ep_20260426/scripts/queue_gpu*.sh`
- Synthetic leave-one-speed-out: `experiment_suites/synthetic_q4_loso_100ep_20260504/scripts/queue_gpu*.sh`

Set `CUDA_VISIBLE_DEVICES` and `PYTHON_BIN` as needed; pass `ALLOW_EXISTING=1` to rerun into an existing output directory.

## Inference

```bash
python src/generate.py --checkpoint final_trained_models/<run>/final --rpm 48 --slip 0.95 ...
```

See `scripts/eval/cli/eval_model.py` for batch evaluation (`--auto_profile` picks settings automatically for long-horizon checkpoints).

Detector weights for slip/speed tracking aren't included; point evaluation at your own YOLO weights (see `slip_analysis/method_b_centroid_tracking/models/README.txt`).

## Citation

```bibtex
@inproceedings{galla2026physcond,
  title={Physics-Conditioned Video Diffusion with Kinematic Priors for Fusion Capsule Polishing},
  author={Galla, Shashank and Hanchate, Abhishek and Biener, Monika and Bhandarkar, Suhas and Bukkapatnam, Satish},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## License

MIT. See `LICENSE`.
