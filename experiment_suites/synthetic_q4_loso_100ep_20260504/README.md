# Synthetic Q4 LOSO 100-Epoch Suite

Leave-one-speed-out training on `data_synthetic_q4`.

Each fold uses an isolated metadata directory under `split_data/holdout_<rpm>/`
so GPU0 and GPU1 can run in parallel without racing on split CSVs.

Schedule:

- GPU0: holdout 10, then holdout 20.
- GPU1: holdout 30, then holdout 40.

Defaults mirror the existing synthetic q4 100-epoch runs: full A1 physics,
q4 resolution (`RESIZE_FACTOR=1.0`), 100 epochs, synthetic C-slip tracking,
and sweep slips `0.2,0.4,0.6,0.8`.

