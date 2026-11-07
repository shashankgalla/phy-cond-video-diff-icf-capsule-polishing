# PhysDiff-Polish (ICF polishing physics-conditioned video diffusion)

Standalone artifact for **Stable Video Diffusion (SVD-xt) + LoRA + disentangled physics conditioning** trained on polishing videos. This folder was exported from the full research workspace: it omits exploratory code and keeps training, evaluation, queued experiment suites, frozen split CSVs, and released checkpoints under `final_trained_models/`.

**Training extensions in this bundle:** `src/train.py` supports **`--temporal_subsample`** (frame stride), **`--slip_beta_a` / `--slip_beta_b`**, and **`--slip_cfg_dropout`** for the long-T R1 suite — see `r1_longT_experiments/README.md`.

## Layout

| Path | Role |
|------|------|
| `src/` | `train.py`, `generate.py`, `model.py`, `dataset.py`, losses |
| `scripts/ablations/` | Per-ablation wrappers + `run_expt.sh` pipeline |
| `scripts/eval/` | Unified eval CLI (`cli/eval_model.py`, slip sweep, perceptual, …) |
| `experiment_suites/` | Date-stamped **queue scripts** matching paper experiments + `split_data/` |
| `final_trained_models/` | **`final/`** only (LoRA + `physics_mlp.pt` + configs; `best/` / samples removed to save space) |
| `r1_longT_experiments/` | **Long-T (stride-10) chain** described in the paper supplement — `run_chain.sh` + per-stage logs |
| `slip_analysis/method_b_centroid_tracking/` | **Tracking-specific eval** code + YAML configs |

## Environment

```bash
cd physdiff_icf_polish_release
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # adjust CUDA
pip install -r requirements.txt
accelerate config  # or use bundled configs/accelerate_config*.yaml
```

Optional: mirror SVD weights locally at `models/stable-video-diffusion-img2vid-xt` (otherwise Hugging Face `stabilityai/stable-video-diffusion-img2vid-xt` is used).

## Data

- **Real polishing:** place `metadata.csv` (and splits) under `data/`. Schema is documented in `data/README.txt` and `src/dataset.py`.
- **Synthetic Q4:** see `data_synthetic_q4/README.txt` and `scripts/prepare_synthetic_q4_dataset.py`.
- **Absolute paths in `experiment_suites/*/split_data`:** CSVs may still reference paths from the original machine. Rewrite `source_dir` with your root, or symlink your dataset at those paths — see `docs/DATA_LAYOUT.md`.

## Train (single experiment)

```bash
# Full pipeline (splits → train → eval_videos → slip metrics), name becomes checkpoints/<NAME>/
export METADATA_CSV="$PWD/data/metadata.csv"   # or fold-specific CSV
bash scripts/run_expt.sh MY_EXPERIMENT --epochs 100 ...
```

Shortcuts for textbook ablations (and effective-batch helpers):

```bash
bash scripts/ablations/A1_both.sh
bash scripts/ablations/A2_film.sh
bash scripts/reproduce/A5_eff_bs8.sh   # 100 epochs; see scripts/reproduce/README.txt
```

Long-T R1 chain (100 epochs, stride 10):

```bash
bash r1_longT_experiments/run_chain.sh   # or run individual stage scripts
```

See **`docs/EXPERIMENTS.md`** for mapping every folder in `final_trained_models/` to suites or scripts.

## Reproduce queued paper runs

- **Full-scale A1 (100 ep, stratified ratio loss):** `experiment_suites/A1_fullscale_100ep_20260425/scripts/queue_gpu*.sh`
- **Real LOSO RPM holdout:** `experiment_suites/A1_loso_100ep_20260426/scripts/queue_gpu*.sh`
- **Synthetic Q4 LOSO:** `experiment_suites/synthetic_q4_loso_100ep_20260504/scripts/queue_gpu*.sh`

Set `CUDA_VISIBLE_DEVICES`, `ALLOW_EXISTING=1` if rerunning, and `PYTHON_BIN` if needed.

## Checkpoints shipped here

Everything under `final_trained_models/<run_id>/` corresponds to directories listed in `docs/EXPERIMENTS.md`. LoRA README files inside checkpoints may mention an old absolute base_model path on disk; inference still resolves the base model from `--pretrained_model` / HF.

## YOLO weights (physics / slip evaluation)

Evaluation scripts expect detector weights beside the tracking YAML (see `slip_analysis/method_b_centroid_tracking/models/README.txt`). This release does **not** ship `.pt` files (none were present in the source tree).

## Inference

See `src/generate.py` and `scripts/eval/cli/eval_model.py` (with `--auto_profile` for long-horizon / `longT` checkpoints).

