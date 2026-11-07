# Shared BASE_ARGS for PhysDiff-Polish ablations.
# Source this at the top of each ablation script to populate BASE_ARGS.
# Keep in sync with scripts/run_expt.sh + src/train.py argparse.

BASE_ARGS=(
  --epochs 50
  --batch_size 2 --grad_accum 4
  --lr 1e-4 --lr_physics_mlp 5e-4
  --lora_rank 32 --lora_alpha 32
  --lambda_dynamics 0.05 --lambda_ratio 0.0
  --lambda_temporal 0.08
  --lambda_disentangle 0.01 --lambda_contrastive 0.01
  --lambda_recon 1.0 --lambda_ssim 0.5
  --physics_warmup_epoch 10 --physics_ramp_epochs 5
  --conditioning_mode cross_attn
  --seed 42
)
