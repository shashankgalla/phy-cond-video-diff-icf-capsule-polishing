Helper launchers for checkpoints named `A5_eff_bs*`.

- Each script passes **`--epochs 100`** after `BASE_ARGS`, matching the deployed checkpoints and the paper.
- Batch / grad-accum pairings: see `docs/EXPERIMENTS.md`.

Run from repo root, e.g. `bash scripts/reproduce/A5_eff_bs8.sh`.

Optional W&B: add to the same line as in `scripts/ablations/run_expt.sh` (`--use_wandb`).
