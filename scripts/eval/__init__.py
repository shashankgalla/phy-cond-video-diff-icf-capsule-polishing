"""scripts.eval — Unified evaluation pipeline for PhysDiff-Polish.

Stages
------
  perceptual   PSNR/SSIM/LPIPS/FID/FVD on the test split (5 seeds, mean ± std).
  slip_test    Slip / ω_c estimation on test-split clips (per-clip slip_gt
               taken from metadata; for the real suite this is ~0.95 with
               small per-clip variation, for synthetic it is the conditioned
               S_C used at render time).
  slip_sweep   Controllability sweep on a fixed (scene × rpm × slip) grid:
                 - synthetic suite: 4 scenes × 4 rpm × 4 slip = 64 clips
                 - real      suite: 4 scenes × 4 rpm × 4 slip = 64 clips

Two suite presets live in ``suites.py``:
    SUITES["synthetic"]   – Blender controlled-c-slip videos (480×48)
    SUITES["real"]        – real polishing videos (480×48 generated, scaled
                            from 2040-wide camera calibration)

The driver in ``cli/eval_model.py`` orchestrates the three stages for one
``--model_dir`` and one ``--suite``. The robust ω_c estimator with eight
gating layers and explicit attrition reporting lives in ``tracking.py``.
"""
