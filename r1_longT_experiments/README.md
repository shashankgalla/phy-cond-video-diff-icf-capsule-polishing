## R1 Long-temporal baseline experiments (`r1_longT_experiments/`)

Sequential pipeline retrains an **A3-style phys fine-tuning recipe at `temporal_subsample = 10`**
(`frame_stride=10` via `train.py`): 30 latent frames spaced by 10 raw frames spans about **3.0 s** at **fps=100** (vs ~0.3 s at stride 1).

All scripted runs fix **effective batch `4 x 4`**, **`--epochs 100`**, and share the knobs in **`_common_longT.sh`**.
This release **`src/train.py`** adds **`--temporal_subsample`**, **`--slip_beta_a` / `--slip_beta_b`**, and **`--slip_cfg_dropout`** (zeros slip + interaction cross-attention tokens with independent probability).

### Order

| # | Script | Resume from | Mode | Slip prior train-time | Slip-CFG dropout |
|---|--------|-------------|------|------------------------|-------------------|
| 0 | `E0_pretrain_longT.sh` | (fresh SVD load) | `cross_attn` | Beta(199.5,10.5) dataset default | `0` |
| 1 | `R1a_phys_ft_longT.sh` | `checkpoints/E0_longT_pretrain/final` | `cross_attn` | default | `0` |
| 2 | `R1b_phys_ft_longT_widePrior.sh` | E0 `/final` | `cross_attn` | **Beta(50, 5)** via CLI flags | `0` |
| 3 | `R1c_film_longT.sh` | (fresh) | **`film`** | default | `0` |
| 4 | `R1d_phys_ft_longT_slipCFG.sh` | E0 `/final` | `cross_attn` | default | **`0.3`** |

`R1a` / `R1b` / `R1d` use **`--freeze_lora`** and **`--physics_warmup_epoch 0 --physics_ramp_epochs 0`** (physics losses on from step 1 of that stage).

### Outputs

Writes under this artifact root (`PROJECT_ROOT`, parent of `r1_longT_experiments/`):

- **`checkpoints/<EXPT>/final`** (+ training artifacts beside it as produced by `train.py`)

And under **`r1_longT_experiments/`**:

- **`logs/<EXPT>.log`**
- **`pids/*.pid`** (best-effort, during each stage)
- **`status/_summary.tsv`** — appended exit codes (TSV header on first append)

Master orchestrator: **`run_chain.sh`** drops **`pids/_master.pid`** for convenience.

### Launch

```bash
cd /path/to/physdiff_icf_polish_release
export CUDA_VISIBLE_DEVICES=0
export NUM_GPUS=1
export METADATA_CSV=/path/to/data/metadata.csv      # splits must exist
# optional logging:
# export USE_WANDB=1

nohup bash r1_longT_experiments/run_chain.sh \
  > r1_longT_experiments/logs/_master.log 2>&1 &
echo $! > r1_longT_experiments/pids/_master.chain.pid
```

Override Python with **`PYTHON_BIN=/path/to/python`**.

Individual stages:

```bash
bash r1_longT_experiments/E0_pretrain_longT.sh
```

Copy **`final/`** checkpoints into **`final_trained_models/<same_name>/`** for parity with the paper bundle layout.

### Caveats (verbatim intent from author notes)

- CSV clip windows expose **30 contiguous raw frames**, but stride 10 needs **290 following** frames unless the dataset clamps / repeats trailing frames (**~few % clips** on some regimes). Accepted by design during training runs.
- **Single seed (42)**; multi-seed CIs are assembled at downstream eval time.

### Slip grid for wide-prior sweep (evaluation)

Sweep slip grids remain configured in **`scripts/ablations/run_expt.sh`**-style pipelines or **`scripts/eval/`** wrappers; widen cells when analysing **R1b** versus the default real band (**as in your notebooks**).

