# A1 Full-Scale 100-Epoch Suite

Date: 2026-04-25

This suite runs the production A1 experiments with the corrected A1 pipeline:

- persistent per-clip CSV slip values
- stratified `L_ratio` support for ratio-enabled runs
- corrected circular-projection slip evaluation
- in-distribution slip sweep grid: `0.92,0.94,0.96,0.98`
- track-level physical validity metrics

Training settings:

- epochs: `100`
- batch size: `4`
- gradient accumulation: `3`
- effective batch per single GPU: `12`
- conditioning: `cross_attn`
- temporal loss: `lambda_temporal=0.08`
- physics warmup/ramp: `10/5`
- evaluation clips: `all`

Queues:

- GPU 0: three `A1_both` seed repeats, seeds `42,43,44`
- GPU 1: three A1 ablations, seed `42`

Standard outputs remain in the repo's normal locations:

- checkpoints: `checkpoints/<experiment>`
- eval outputs: `eval_results/<experiment>`
- training logs: `training_<experiment>.log`

This suite folder contains queue logs, pids, scripts, and symlinks under
`links/` so the batch can be monitored from one place.
