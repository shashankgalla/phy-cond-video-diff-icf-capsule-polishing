# Evaluation Process Documentation

This document describes the evaluation pipeline used for the polishing video
models: how videos are generated, how contact motion is recovered with YOLO
detection and tracking, how speed and slip are estimated, which metrics are
reported, and what safeguards were added to make the evaluation robust.

The implementation lives under `scripts/eval/`. The main entry point is
`scripts.eval.cli.eval_model`, which runs three stages:

1. `perceptual`: image/video quality metrics on the held-out test split.
2. `slip_test`: slip and contact-speed recovery on the test split.
3. `slip_sweep`: controllability over a fixed RPM × slip × scene grid.

Outputs are written to:

```text
eval/<model_id>/<real|synthetic>/
  perceptual/
  slip_test/
  slip_sweep/
  model_summary.json
```

## Suites And Inputs

The evaluator supports two suites, both using 30-frame, 100 FPS videos generated
at 480 × 48.

- `real`: uses `data/test.csv`, real YOLO weights, and a narrow physically
  plausible slip sweep `0.92, 0.94, 0.96, 0.98`.
- `synthetic`: uses `data_synthetic_q4/test.csv`, synthetic YOLO weights, and a
  wider slip sweep `0.20, 0.40, 0.60, 0.80`.

Both suites use the same **conditioning RPM label** grid:

```text
10, 20, 30, 40
```

These are the values stored in the dataset CSV `rpm` column and are the values
that get normalized into `physics_params[0]`. They are not the measured physical
tool speeds for the real rig.

For physical kinematics, those labels map to the experimental setpoints:

```text
10 -> 21 RPM
20 -> 48 RPM
30 -> 78 RPM
40 -> 108 RPM
```

This distinction is critical:

- Conditioning uses the CSV `rpm` label: `10, 20, 30, 40`, normalized by
  `PolishingVideoDataset` as `(rpm - 10) / (40 - 10)`. The actual tensor passed
  to the model is therefore `0.0, 0.333..., 0.666..., 1.0`.
- Ground-truth physics uses **physical RPM**: `21, 48, 78, 108`, because contact
  speed depends on the actual rotating tool speed.

Using model-space RPM in the kinematic equations would understate angular speed
by roughly 2× to 2.5×.

In other words: the model never sees `21/48/78/108` as its RPM conditioning
input. It sees the normalized version of `10/20/30/40`. The evaluator only uses
`21/48/78/108` when computing `ω_p`, `ω_c_gt`, plausibility windows, and related
physics metrics.

### What The Dataset Actually Returns

`src/dataset.py` builds the conditioning vector as:

```text
rpm_norm = (clip["rpm"] - 10) / (40 - 10)
physics_params = [rpm_norm, slip_raw]
```

For real test videos:

- `data/test.csv` contains `rpm=10/20/30/40`.
- The source paths reveal the physical videos, e.g. `base_v_groove_rpm_21` or
  `base_v_groove_rpm_108`, but the CSV `rpm` column has already been remapped to
  the conditioning labels.
- The slip value is read from the CSV `slip` column, around `0.95`.

For synthetic q4 videos:

- `data_synthetic_q4/test.csv` contains both `rpm` and `raw_rpm`.
- `rpm` is the remapped conditioning label `10/20/30/40`.
- `raw_rpm` is the physical RPM `21/48/78/108`.
- `PolishingVideoDataset` uses `rpm`, not `raw_rpm`, for `physics_params[0]`.
- The slip value is read from the CSV `slip` column, matching the synthetic
  controlled slip target.

So the exact conditioning contract for both real and synthetic test data is:

```text
physics_params[0] = normalized(CSV rpm label: 10/20/30/40)
physics_params[1] = raw slip S_C from CSV
```

### Is Normalized Label RPM An Issue?

For **generation/evaluation consistency**, no: the model was trained with
`physics_params[0]` produced by `PolishingVideoDataset`, so evaluation must feed
the same normalized CSV label. Feeding physical RPM values such as `21, 48, 78,
108` directly would be out of distribution and would not match what the model
learned.

For **physical interpretation**, yes, it is an important caveat: the model's RPM
conditioning channel is a normalized label that is one-to-one with physical
speed, not the physical RPM itself. This means the model can learn/control the
four speed levels, but the absolute physical speed scale must be restored during
evaluation before computing `ω_p`, `ω_c_gt`, `R_T_gt`, plausibility windows, and
all speed/slip metrics.

The same caveat applies to physics-informed training losses that reconstruct RPM
as `rpm_norm * (40 - 10) + 10`: those losses used the dataset's label scale,
not the physical `21/48/78/108` RPM scale. This is **not retroactively fixed**
for already-trained checkpoints; their generations reflect the training setup
they saw. What the current evaluator fixes is the **reported metric scale**: it
applies the suite-level label-to-physical RPM mapping before computing `ω_p`,
`ω_c_gt`, `R_T_gt`, plausibility windows, and speed/slip errors.

### LOSO Models

Leave-one-speed-out checkpoints are detected by folder names containing
`loso_holdout10`, `loso_holdout20`, `loso_holdout30`, or `loso_holdout40`.

With `--auto_profile`, `eval_model.py` routes those checkpoints to:

```text
experiment_suites/A1_loso_100ep_20260426/split_data/holdout_<rpm>/test.csv
```

Those fold-specific `test.csv` files contain only the held-out speed, so LOSO
metrics are evaluated on the truly unseen-speed split rather than the global
`data/test.csv`.

## End-To-End Flow

For one model and one suite:

1. Load the checkpoint from `<model_dir>/final`.
2. Infer suite/profile from the model directory when `--auto_profile` is used.
3. Run each stage for five seeds: `0, 1, 2, 3, 4`.
4. For each seed, generate videos from the test sample or sweep cell.
5. For perceptual evaluation, compare generated videos against ground truth.
6. For slip evaluation, run YOLO detection + tracking on generated videos.
7. Convert tracked contact motion into angular contact speed `ω_c`.
8. Convert `ω_c` into transfer ratio `R_T` and estimated slip `S_C`.
9. Summarize each seed, then aggregate mean and standard deviation across seeds.

## Kinematic Model

The evaluator follows the single-contact slip relationship used in the existing
physics analysis.

Let:

- `S_C` be slip.
- `θ` be the contact angle, default 45 degrees.
- `ω_p` be the physical tool angular speed in rad/s.
- `ω_c` be the contact angular speed in rad/s.
- `R_T` be the transfer ratio from tool speed to contact speed.

Definitions:

```text
ω_p = physical_rpm * 2π / 60

R_T = (1 + S_C * sin(θ)) / (1 + sin(θ))

ω_c = ω_p * R_T

S_C_est = (ω_c_est * (1 + sin(θ)) / ω_p - 1) / sin(θ)
```

The evaluator reports both `ω_c` metrics and `R_T` metrics. `R_T` is easier to
read physically, while `ω_c` is the directly measured angular quantity.

## YOLO Detection And Tracking

Slip evaluation does not use a learned regression head for speed. It estimates
speed from object motion in generated videos:

1. Each generated MP4 is decoded frame by frame.
2. A suite-specific YOLO model detects the contact/particle/object target.
3. Detections are converted into tracker inputs:
   - bounding box,
   - confidence,
   - covariance derived from confidence.
4. `UncertaintyAwareTracker` associates detections across frames using a
   Mahalanobis + IoU association strategy.
5. Tracks are grouped by `track_id` and each point stores:
   - frame index,
   - x/y centroid,
   - x uncertainty `sigma_x`,
   - detector confidence.

The detector is loaded once per evaluation run. A fresh tracker is created for
each video so track state cannot leak across clips.

## Track-To-Speed Estimation

For each track, the x coordinate is converted into an angular position on the
projected circular orbit.

The orbit geometry is suite-specific:

- real calibration was measured on 2040-wide source frames and rescaled to the
  generated width;
- synthetic calibration is already in the generated coordinate system.

For a centroid x position:

```text
u = (x - x_center) / orbit_radius_px
θ_raw = arccos(clip(u, -1, 1))
```

Because `arccos` folds the orbit, the evaluator unwraps projected angles using
the sign of x motion. Then it fits:

```text
θ_unwrapped(t) ≈ slope * t + intercept
```

The fitted slope is the signed angular contact speed estimate for that track:

```text
ω_track_signed = slope
```

Clip-level `ω_c` is not a simple mean. The evaluator:

1. filters bad tracks,
2. removes cross-track outliers,
3. checks sign consistency,
4. reports the weighted median magnitude with the majority sign.

Weights are:

```text
weight = n_points * max(fit_R2, 0)
```

This makes longer, better-fit tracks more influential while limiting the effect
of outliers.

## Robustness Gates

Generated videos are short and noisy: at low RPM, a 30-frame clip may cover only
a small arc, and YOLO may fragment tracks. The evaluator therefore surfaces
attrition explicitly instead of trusting every track.

The following gates are applied:

1. **YOLO confidence gate**: default confidence threshold is 0.40, raised from
   looser legacy settings to reduce domain-shift false positives.
2. **Track length gate**: track must have at least 50% of clip frames and at
   least 8 points.
3. **Angular range gate**: fitted track must cover at least 0.10 radians.
4. **Projection singularity gate**: tracks spending more than 50% of points near
   `|u| > 0.95` are rejected because `arccos` is unstable near orbit endpoints.
5. **Linear fit quality gate**: per-track `R²` must be at least 0.70.
6. **Cross-track MAD outlier gate**: track slopes farther than
   `2.0 * 1.4826 * MAD` from the median slope are rejected.
7. **Direction consistency gate**: at least 70% of kept tracks must share the
   majority slope sign for `direction_consistent=True`.
8. **Plausibility gate**: clip-level `ω_c` must lie inside a suite-level
   physically plausible window built from the physical RPM grid and slip grid.
9. **GT-near gate**: when ground truth is available, a stricter diagnostic gate
   checks `|ω_c_est - ω_c_gt| <= 0.5 * ω_c_gt`.

The summary reports metrics under three views:

- `raw`: every clip with a finite estimate.
- `plausibility`: only clips passing the GT-free physical plausibility gate.
- `plausibility_gt_near`: clips passing plausibility and the GT-near diagnostic
  gate.

This avoids hiding failures: the `health` block reports how many clips and
tracks survived each gate.

## Perceptual Evaluation

The perceptual stage evaluates generated videos against test-set ground truth.

For each seed:

1. Select all test clips unless `--num_clips` limits the set.
2. Use each sample's first frame as the conditioning image.
3. Generate a video with that sample's RPM/slip conditioning.
4. Compare generated frames to ground-truth frames.
5. Write `seed_<k>/summary.json` and `seed_<k>/per_clip.csv`.

Across five seeds, `multiseed_summary.json` reports mean and standard deviation.

### Perceptual Metrics

#### PSNR

Peak Signal-to-Noise Ratio compares pixel reconstruction error:

```text
MSE = mean((I_gt - I_gen)^2)
PSNR = 20 * log10(MAX_I) - 10 * log10(MSE)
```

For uint8 images, `MAX_I = 255`. Higher is better.

#### SSIM

Structural Similarity compares local luminance, contrast, and structure between
generated and ground-truth frames. It is computed frame-wise and averaged.
Higher is better.

#### LPIPS

Learned Perceptual Image Patch Similarity measures distance in a pretrained
AlexNet feature space. Lower is better.

The evaluator batches LPIPS frame comparisons. By default, LPIPS runs on CPU in
the current robust mode to avoid GPU memory contention with the diffusion
pipeline. Set `EVAL_PERCEPTUAL_METRICS_CUDA=1` only when there is enough VRAM.

#### FID

Fréchet Inception Distance compares distributions of Inception features from
generated and ground-truth frames:

```text
FID = ||μ_gt - μ_gen||² + Tr(Σ_gt + Σ_gen - 2(Σ_gt Σ_gen)^(1/2))
```

Lower is better.

FID is computed over all frames from the evaluated videos.

#### FVD

Fréchet Video Distance compares video-level features from a pretrained
`torchvision` `r3d_18` video model. It uses the same Fréchet form as FID, but on
temporal video features instead of per-frame image features. Lower is better.

When `r3d_18` is unavailable or too few clips are present, the legacy
optical-flow histogram proxy is used as a fallback.

FVD confidence intervals are bootstrapped. The default number of bootstrap
resamples is controlled by:

```text
EVAL_FVD_BOOTSTRAP=256
```

Set it to `1000` for tighter but slower confidence intervals.

## Slip Test Evaluation

`slip_test` evaluates whether generated videos preserve the target physical
slip on the held-out test split.

For each test sample and seed:

1. Read the sample's conditioning image, RPM, and slip from the metadata.
2. Generate one video using those conditions.
3. Compute ground-truth `ω_p`, `R_T_gt`, and `ω_c_gt` from the physical RPM and
   slip.
4. Run YOLO + tracker.
5. Estimate `ω_c`.
6. Apply per-suite scalar calibration:

```text
ω_c_est_calibrated = ω_c_est_raw / c_suite
```

7. Convert calibrated `ω_c` to `R_T_est` and `S_C_est`.
8. Write per-clip and summary metrics.

The calibration constants are stored in:

```text
scripts/eval/calibration/real.json
scripts/eval/calibration/synthetic.json
```

They correct small systematic projection/calibration bias measured on known
videos. If a calibration file is missing, `c_suite=1.0` is used and a warning is
printed.

### Slip Test Metrics

#### `omega_c_mae`

Mean absolute error in contact angular speed:

```text
mean(|ω_c_gt - ω_c_est_calibrated|)
```

Lower is better. This is the primary physically measured error.

#### `omega_c_mape`

Mean absolute percentage error:

```text
mean(|ω_c_gt - ω_c_est_calibrated| / |ω_c_gt|)
```

Lower is better.

#### `omega_c_spearman`

Spearman rank correlation between `ω_c_gt` and `ω_c_est_calibrated`.
Higher is better. This checks monotonic ordering rather than absolute magnitude.

#### `omega_c_mae_ci_*`

Bootstrap confidence interval over per-clip absolute `ω_c` errors:

- `omega_c_mae_ci_mean`
- `omega_c_mae_ci_lo`
- `omega_c_mae_ci_hi`

#### `R_T_mae`

Mean absolute error in transfer ratio:

```text
R_T_est = ω_c_est_calibrated / ω_p
mean(|R_T_gt - R_T_est|)
```

Lower is better. This is retained because it is easier to interpret than
angular speed, even though it is directly derived from `ω_c`.

#### Health Metrics

The `health` block reports whether the estimator itself is reliable:

- number of total clips,
- number of clips with finite estimates,
- fraction passing plausibility,
- fraction passing GT-near,
- direction-consistency fraction,
- median tracks kept,
- median total tracks.

These values are used to detect evaluation failure modes, not model quality
alone.

## Slip Sweep Evaluation

`slip_sweep` is the controllability evaluation. It does not only ask whether the
model reconstructs held-out clips; it asks whether changing conditioning axes
changes the generated motion in the expected direction.

The default grid is:

```text
4 scenes × 4 RPMs × 4 slips = 64 cells per seed
```

For real models:

```text
RPM:  10, 20, 30, 40       (conditioning labels)
Slip: 0.92, 0.94, 0.96, 0.98
```

For synthetic models:

```text
RPM:  10, 20, 30, 40
Slip: 0.20, 0.40, 0.60, 0.80
```

Each cell uses a deterministic seed derived from the global seed, scene index,
RPM, and slip value. This ensures that all checkpoints are compared on the same
conditioning grid.

### Sweep Metrics

The sweep includes all slip-test magnitude metrics, plus axis-controllability
metrics.

#### `slip_axis_R_T_rank_acc_mean`

For each fixed `(scene, rpm)` group, compare all slip pairs. A pair is counted
correct if the ordering of `R_T_est_calibrated` matches the ordering of
`R_T_gt`.

```text
rank_acc = correct_pairs / total_pairs
```

Then average across groups. Higher is better.

This tests whether increasing slip changes the generated contact dynamics in
the correct direction while scene and RPM are fixed.

#### `speed_axis_omega_c_rank_acc_mean`

For each fixed `(scene, slip_gt)` group, compare all RPM pairs. A pair is
correct if the ordering of `ω_c_est_calibrated` matches the ordering of
`ω_c_gt`.

Higher is better.

This tests whether increasing speed changes generated contact speed correctly
while scene and slip are fixed.

#### `slip_axis_R_T_spearman`

Spearman correlation between `slip_gt` and `R_T_est_calibrated` across the sweep.
Higher is better.

`R_T` is used instead of raw `ω_c` for the slip axis because it removes the
direct multiplicative effect of tool RPM.

#### `speed_axis_omega_c_spearman`

Spearman correlation between RPM and `ω_c_est_calibrated` across the sweep.
Higher is better.

Raw `ω_c` is used for the speed axis because the expected effect of RPM is
directly on contact angular speed.

#### Rank Accuracy Confidence Intervals

Rank accuracies are summarized with bootstrap confidence intervals:

- `*_ci_mean`
- `*_ci_lo`
- `*_ci_hi`

## Metrics Intentionally Not Used As Headline Metrics

Some legacy metrics were removed or demoted because they are redundant or less
physically meaningful:

- `slip_mae`: derived by inverting `ω_c`; useful for inspection but less direct
  than `ω_c_mae`.
- `slip_r2`: largely an affine reparameterization of ratio/speed behavior.
- `slip_axis_slip_rank_acc`: redundant with `slip_axis_R_T_rank_acc`.

The headline slip metrics therefore focus on directly measured speed
(`ω_c_mae`, `ω_c_mape`, `ω_c_spearman`) plus interpretable transfer ratio
(`R_T_mae` and sweep rank accuracy).

## Robustness And Reproducibility Measures

The current evaluation pipeline includes the following safeguards:

- **Five-seed evaluation** for all stages, with mean and standard deviation
  reported across seeds.
- **Deterministic per-clip/per-cell seeds**, so repeated runs and cross-model
  comparisons use the same stochastic setup.
- **Separate real and synthetic suites**, with suite-specific data, YOLO
  weights, calibration, orbit geometry, and slip grids.
- **Correct physical RPM mapping**, so kinematics use actual tool RPM instead
  of model-space labels.
- **LOSO auto-profiling**, so leave-one-speed-out models are evaluated on
  fold-specific unseen-speed test CSVs.
- **Per-suite orbit calibration**, rescaled to generated video width before
  angle estimation.
- **YOLO confidence thresholding** and covariance-aware tracking.
- **Fresh tracker per video** to avoid cross-clip state leakage.
- **Track quality gates** for length, angular range, singularity, and linear
  fit quality.
- **Cross-track robust aggregation** using MAD outlier rejection and weighted
  median magnitude.
- **Sign-consistency reporting**, so reverse-motion or mixed-direction failures
  are not hidden by absolute values.
- **GT-free plausibility gate** and **GT-aware diagnostic gate** reported
  side-by-side.
- **Health/attrition reporting**, so low metric quality can be attributed to
  model behavior or tracking failure.
- **Calibration scalar `c_suite`**, fitted once per suite and applied uniformly.
- **Metric-model GPU memory protection**, where LPIPS/FID/FVD torch models run
  on CPU by default during perceptual evaluation to avoid CUDA contention with
  the diffusion pipeline. GPU metric execution can be re-enabled with
  `EVAL_PERCEPTUAL_METRICS_CUDA=1` when enough VRAM is available.
- **FVD bootstrap control**, with `EVAL_FVD_BOOTSTRAP` defaulting to 256 for a
  stable speed/CI tradeoff.

## Running The Evaluator

Recommended end-to-end command:

```bash
python -u -m scripts.eval.cli.eval_model \
    --model_dir final_trained_models/<model_name> \
    --auto_profile \
    --output_root eval/ \
    --seeds 0,1,2,3,4
```

Two-GPU batch launch:

```bash
bash scripts/eval/run_batch_gpu0.sh
bash scripts/eval/run_batch_gpu1.sh
```

Logs are written to:

```text
logs/eval_mass/gpu0_<model>.log
logs/eval_mass/gpu1_<model>.log
```

## Output Files

Per stage:

```text
seed_<k>/per_clip.csv
seed_<k>/summary.json
multiseed_summary.json
```

Additional files:

- `slip_sweep/seed_<k>/per_cell.csv`: sweep cell aggregates.
- `per_track/*.csv`: optional track-level diagnostics when `--save_per_track`
  is used.
- `videos/*.mp4`: optional generated videos when `--save_videos` is used.
- `model_summary.json`: top-level profile and stage summaries.

## Interpreting Results

Use perceptual metrics to answer:

- Are generated videos visually close to the held-out videos?
- Are frame distributions and temporal distributions realistic?

Use `slip_test` to answer:

- Does the model preserve the physical slip/speed implied by held-out test
  conditions?

Use `slip_sweep` to answer:

- Does the model respond monotonically and correctly when RPM or slip
  conditioning is changed?

Always inspect the `health` block with the headline metrics. A low error with
very low estimate coverage is not trustworthy; a high error with high coverage
is a stronger indication of a model/control failure.
