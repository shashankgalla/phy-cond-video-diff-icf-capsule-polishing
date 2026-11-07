## `final_trained_models` index

Every top-level folder under `final_trained_models/` in this artifact is documented below with **how we reproduced it** in the parent project. Checkpoint names ending in `_gpu0` / `_gpu1` only record which GPU queue launched the job.

### Real data — full-scale A1 variants (100 epochs, stratified ratio loss)

| Checkpoint directory | How to reproduce |
|----------------------|------------------|
| `A1_both_100_strat_s42_gpu0` | `experiment_suites/A1_fullscale_100ep_20260425/scripts/queue_gpu0.sh` (first job, seed 42); or mimic its `bash scripts/run_expt.sh …` invocation |
| `A1_dyn_only_100_s42_gpu1`, `A1_none_100_s42_gpu1`, `A1_ratio_only_100_strat_s42_gpu1` | Same suite, `scripts/queue_gpu1.sh` |
| *Extra seeds (`_s43_`, `_s44_`) if you add them* | `queue_gpu0.sh` lists those jobs |

### Real data — A1 LOSO (hold out one RPM entirely per fold)

| Checkpoint directory | Reproduce |
|----------------------|-----------|
| `A1_loso_holdout{10,20}_100_strat_s42_gpu0` | `experiment_suites/A1_loso_100ep_20260426/scripts/queue_gpu0.sh` |
| `A1_loso_holdout{30,40}_100_strat_s42_gpu1` | `experiment_suites/A1_loso_100ep_20260426/scripts/queue_gpu1.sh` |

Each fold uses **`METADATA_CSV`** copied into `experiment_suites/.../split_data/holdout_<rpm>/metadata.csv` and `make_splits.py` honors `holdout_<rpm>/test.csv`.

### Conditioning / physics objective ablations (50-epoch shorthand scripts)

| Checkpoint | Launch script |
|------------|---------------|
| `A2_film` | `scripts/ablations/A2_film.sh` |
| `A2_raw_scalar` | `scripts/ablations/A2_raw_scalar.sh` |
| `A3_joint` | `scripts/ablations/A3_joint.sh` |
| `A3_pretrain` *(first stage only)* | Produced by **`scripts/ablations/A3_phys_finetune.sh`** before the second stage, or run the pretrain block from that file alone with name `A3_pretrain` |
| `A3_phys_finetune` | Second stage in **`scripts/ablations/A3_phys_finetune.sh`** (resumes from `checkpoints/A3_pretrain/final`, `--freeze_lora`) |

### Effective batch (`A5_eff_bs*`)

Deployed checkpoints **`A5_eff_bs{N}`** use **effective batch size** **N** = **`batch_size × grad_accum`** on one GPU (**100 epochs**):

| Directory | `batch_size` | `grad_accum` | Helper |
|-----------|---------------|----------------|--------|
| `A5_eff_bs2` | 1 | 2 | `scripts/reproduce/A5_eff_bs2.sh` |
| `A5_eff_bs4` | 1 | 4 | `scripts/reproduce/A5_eff_bs4.sh` (same pattern as archived `scripts/ablations/_duplicates_of_A1_both/A5_b8.sh`) |
| `A5_eff_bs8` | 2 | 4 | `scripts/reproduce/A5_eff_bs8.sh` (same as `A5_b16.sh`) |
| `A5_eff_bs16` | 4 | 4 | `scripts/reproduce/A5_eff_bs16.sh` (same as `A5_b32.sh`) |

See **`scripts/reproduce/README.txt`**.

### Fourier width (`A6_K*`)

| Directory | Launch |
|-----------|--------|
| `A6_K4`, `K8`, `K16`, `K32` | `scripts/ablations/A6_K4.sh` … `scripts/ablations/A6_K32.sh` |

### Synthetic Q4 — non-LOSO

| Directory | Typical launch |
|-----------|----------------|
| `synthetic_q4_A1_both`, `dyn_only`, `none`, `ratio_only` | `scripts/run_synthetic_cslip_q4_pair.sh`, `scripts/run_synthetic_cslip_q4_dyn_ratio_pair.sh`, or equivalent `METADATA_CSV=data_synthetic_q4/metadata.csv` + `SKIP_SPLITS=1` + `scripts/run_expt.sh synthetic_q4_<variant> …` |

### Synthetic Q4 — LOSO (100 ep)

| Directory | Launch |
|-----------|--------|
| `synthetic_q4_A1_loso_holdout*_100_s42_gpu*` | `experiment_suites/synthetic_q4_loso_100ep_20260504/scripts/queue_gpu0.sh` / `queue_gpu1.sh` |

### Long-horizon (`E0_*`, `R1*_longT*`)

Scripted training lives in **`r1_longT_experiments/`** (`README.md` there matches the paper decision tree). It sets **`--temporal_subsample 10`**, batch **`4 x 4`**, **100 epochs**, and (for R1d) **`--slip_cfg_dropout 0.3`**. These flags require the **release** `src/train.py` (not an older snapshot).

After training, copy **`checkpoints/<name>/final`** to **`final_trained_models/<name>/final`** if you want the same layout as the shipped bundle.

Eval drivers with **`--auto_profile`** / long-T stride remain under **`scripts/eval/run_longT_gpu*.sh`**.

