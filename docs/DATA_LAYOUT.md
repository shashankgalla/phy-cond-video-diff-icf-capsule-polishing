## Absolute paths inside CSV splits

Frozen splits under `experiment_suites/*/split_data/` were generated on one machine and may encode **absolute `source_dir` paths** to frame folders. On a new host you can:

1. **Prefix replace** after copying your data (example — adjust old/new roots):

```bash
OLD=/data/Shashank/cvpr_workshop_spring_2026
NEW=/path/to/physdiff_icf_polish_release
find experiment_suites -name '*.csv' -print0 | xargs -0 sed -i "s|$OLD|$NEW|g"
```

2. **Symlink** the historic path so existing CSVs resolve without editing.

Always keep **`metadata.csv`** colocated with `train.csv` / `val.csv` / `test.csv` inside each fold directory; `scripts/ablations/run_expt.sh` calls `scripts/make_splits.py` unless `SKIP_SPLITS=1` (used by suite queues).

