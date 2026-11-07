# A1 LOSO 100-Epoch Suite

Leave-one-speed-out A1-both experiments using the updated persistent slip CSVs and updated physics/slip evaluation.

Each fold gets an isolated metadata directory under `split_data/holdout_<rpm>/`, so GPU0 and GPU1 can run in parallel without racing on shared `data/train.csv`, `data/val.csv`, or `data/test.csv`.

Split protocol:
- Copy current `data/metadata.csv` with persistent `slip` values into the fold directory.
- Hold out one RPM entirely into `test.csv`.
- Split the other three RPMs into `train.csv` and `val.csv` with temporal splitting.
- Use `TRAIN_FRAC=0.80`, `VAL_FRAC=0.20`, `TEST_FRAC=0.00`, so normal evaluation is held-out speed only.

Training protocol:
- A1-both losses: `lambda_dynamics=0.05`, `lambda_ratio=0.10`.
- `ratio_loss_mode=stratified`.
- `epochs=100`, `batch_size=4`, `grad_accum=3`, effective batch size 12.
- Seed 42 for all LOSO folds.

Queue layout:
- GPU0: holdout 10, holdout 20.
- GPU1: holdout 30, holdout 40.

Logs:
- `logs/gpu0_queue.out`
- `logs/gpu1_queue.out`

PID files:
- `pids/gpu0_queue.pid`
- `pids/gpu1_queue.pid`
