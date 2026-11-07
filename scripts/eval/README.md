# `scripts/eval/` — Unified Evaluation Pipeline

A re-architected evaluation suite that fixes the failure modes documented in
the deep-dive analysis (May 2026):

* short-clip ω_c estimation noise on generated videos,
* metric redundancy between `slip_*` and `ratio_*` quantities,
* loose physical gating that admitted tracking failures,
* coverage gaps and slip-grid mismatch between the real and synthetic
  experimental suites.

It coexists with the older `scripts/physics_slip_eval.py`,
`scripts/slip_sweep_eval.py`, and `scripts/eval_multiseed.py` for
backward comparison; the new pipeline is the recommended one for paper
numbers going forward.

For the full method write-up, including YOLO detection/tracking, speed/slip
estimation, metric definitions, and robustness safeguards, see
`scripts/eval/EVALUATION_PROCESS.md`.

## Two suites, one driver

| Aspect | `synthetic` | `real` |
|---|---|---|
| Data | `data_synthetic_q4/test.csv` | `data/test.csv` |
| Test slip GT | per-clip `sc_target` from CSV | per-clip `slip` from CSV (~0.95) |
| Sweep grid (rpm × slip × scenes) | 4 × 4 × 4 = 64 | 4 × 4 × 4 = 64 |
| Sweep RPMs (model-space) | 10, 20, 30, 40 | 10, 20, 30, 40 |
| Sweep slips | 0.20, 0.40, 0.60, 0.80 | 0.92, 0.94, 0.96, 0.98 |
| YOLO weights | `yolo11n_q4_100img_best.pt` | real `best.pt` |
| Orbit calibration | source 480 wide, x∈[40, 440] | source 2040 wide, x∈[121, 1937] (rescaled) |
| Calibration JSON | `scripts/eval/calibration/synthetic.json` | `scripts/eval/calibration/real.json` |

Both suites generate videos at 480×48, 30 frames at fps=100.

### Model-space vs physical RPM (important!)

`PolishingVideoDataset` builds `physics_params[0]` from the CSV `rpm` column as
`(rpm - 10) / (40 - 10)`. For both real and synthetic evaluation CSVs, that
`rpm` column is the conditioning label `{10, 20, 30, 40}`; the tensor fed to the
model is therefore `{0.0, 0.333..., 0.666..., 1.0}`. The actual experimental
setpoints are `{21, 48, 78, 108}`. Synthetic CSVs also keep those physical values
in `raw_rpm`; real CSVs encode them in the source paths and use the suite lookup.

`SuiteConfig.rpm_model_to_physical` carries the lookup table. The CLIs use
**model-space** RPM for conditioning (so the model sees what it was trained
on) and **physical** RPM for kinematics (`ω_p = rpm_phys × 2π/60`,
`ω_c_gt = ω_p · R_T`). Mixing the two collapses every ω_c estimate by ~2×
because `21/10 ≈ 48/20 ≈ 78/30 ≈ 108/40 ≈ 2.5`. (The legacy
`scripts/slip_sweep_eval.py` had this bug — it used `rpm_val * 2π/60` with
the model-space label.)

### LOSO checkpoints (`loso_holdout{10|20|30|40}`)

Leave-one-speed-out models **must** be evaluated on the fold-specific
``test.csv`` under ``experiment_suites/A1_loso_100ep_20260426/split_data/holdout_<rpm>/``.
Those CSVs contain **only clips at the held-out RPM** (unseen speed during
training).

Pass ``--auto_profile`` to ``eval_model.py`` — it resolves the correct CSV from
the folder name and forwards ``--metadata_csv`` to every stage.

**Note:** LOSO ``test.csv`` files are much larger than the global real test split
(e.g. holdout\_10 has 255 clips vs. 33 for ``data/test.csv``), so perceptual +
slip stages take proportionally longer.

The **slip\_sweep** stage still runs the full 4×4 RPM×slip grid for
controllability, but the conditioning first frames are sampled only from that
fold's CSV (i.e. always at the held-out nominal speed).

### Batch launch (two GPUs)

Lists live in ``scripts/eval/batches/gpu0_models.txt`` (12 runs) and
``gpu1_models.txt`` (12 runs). ``A1_both_*`` is excluded per experiment plan.

```bash
# Terminal A — GPU 0
bash scripts/eval/run_batch_gpu0.sh

# Terminal B — GPU 1
bash scripts/eval/run_batch_gpu1.sh
```

Logs: ``logs/eval_mass/gpu{0,1}_<model>.log``. Outputs:
``eval/<model_id>/<real|synthetic>/``.

### Preflight probe

Before long batches, smoke-load each architecture family:

```bash
python -u -m scripts.eval.cli.smoke_checkpoint --model_dir final_trained_models/A2_film --auto_profile
```

| Stage | What it does |
|---|---|
| **perceptual** | 5-seed PSNR/SSIM/LPIPS/FID/FVD on the test split. Mean ± std reported. |
| **slip_test** | Generate one clip per test sample using metadata-derived `slip_gt`; track and estimate ω_c. |
| **slip_sweep** | Generate the 64-cell controllability grid; report axis-controllability metrics. |

## Robust ω_c estimator (the central fix)

`tracking.py:estimate_omega_c` applies eight gates:

1. **Track length**: `len ≥ max(0.5·num_frames, 8)` AND `theta_range ≥ 0.10 rad`.
2. **Singularity**: drop if `mean(|u|>0.95) > 0.5`.
3. **Linear-fit quality**: per track, drop if `R² < 0.7`.
4. **Cross-track MAD outliers**: drop tracks `> 2·MAD` from the median slope.
5. **Sign consistency**: clip is `direction_consistent` only if ≥ 70% of kept tracks share the slope sign.
6. **Aggregation**: weighted median of |slopes|, weights = `n_points × max(R², 0)`. The clip ω_c carries the majority sign explicitly (no `abs(median(signed))`).
7. **Plausibility (GT-free)**: clip ω_c must lie in the suite's expected window `[0.5·ω_p_min·R_T_min, 2·ω_p_max·R_T_max]`.
8. **GT-near (GT-aware)**: `|ω_c − ω_c_gt| ≤ κ·ω_c_gt` (κ=0.5 default).

Every clip is reported under three views — **raw**, **plausibility**, and
**plausibility+gt-near** — side-by-side. Reviewers see attrition explicitly;
no single number gets cherry-picked.

## Cleaned-up metrics

Reported per gating view:

* `omega_c_mae`, `omega_c_mape`, `omega_c_spearman`, `omega_c_mae_ci_*`
* `R_T_mae` (linear function of `omega_c_mae`; kept for human readability)

For the sweep stage only, an `axes` block:

* `slip_axis_R_T_rank_acc_*` (rank accuracy within fixed `(scene, rpm)` groups)
* `speed_axis_omega_c_rank_acc_*` (within fixed `(scene, slip_gt)`)
* `slip_axis_R_T_spearman`, `speed_axis_omega_c_spearman`

**Intentionally dropped** (affine-redundant duplicates):
`slip_r2`, `slip_mae` as a primary metric, `slip_axis_slip_rank_acc`.

A `health` block always reports attrition fractions, direction-consistency
fraction, and median tracks kept / total.

## Per-suite ω_c calibration

The pipeline applies a single scalar `c_suite` (default 1.0) so the small
geometric bias measured on real videos (~0.02) carries over consistently.
Fit it with:

```bash
python -m scripts.eval.cli.fit_calibration \
    --suite real \
    --calibration_csv calibration/real_clips.csv
```

The CSV needs columns `video_path,rpm,slip[,generated_width]`. Output lands at
`scripts/eval/calibration/<suite>.json` and is loaded automatically by the
slip evaluation drivers.

## File layout produced

```
<output_root>/<model_id>/<suite>/
  perceptual/
    seed_<k>/{per_clip.csv, summary.json}
    multiseed_summary.json
  slip_test/
    seed_<k>/{per_clip.csv, summary.json, [per_track/, videos/]}
    multiseed_summary.json
  slip_sweep/
    seed_<k>/{per_clip.csv, per_cell.csv, summary.json, [per_track/, videos/]}
    multiseed_summary.json
  model_summary.json
```

## Running

End-to-end on one model:

```bash
python -m scripts.eval.cli.eval_model \
    --model_dir   checkpoints/synthetic_q4_A1_both \
    --suite       synthetic \
    --output_root eval/ \
    --seeds       0,1,2,3,4
```

Single stage:

```bash
python -m scripts.eval.cli.eval_slip_sweep \
    --model_dir   checkpoints/synthetic_q4_A1_both \
    --suite       synthetic \
    --output_dir  eval/synthetic_q4_A1_both/synthetic/slip_sweep \
    --seeds       0,1,2,3,4
```

Smoke test (1 seed, fewer cells, save videos for inspection):

```bash
python -m scripts.eval.cli.eval_slip_sweep \
    --model_dir   checkpoints/synthetic_q4_A1_both \
    --suite       synthetic \
    --output_dir  /tmp/smoke \
    --seeds       0 \
    --n_scenes    2 \
    --rpms        10,40 \
    --slips       0.2,0.8 \
    --save_videos
```
