#!/bin/bash
# Training script for PhysDiff-Polish
# Uses accelerate for 2x RTX 4090

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

# Use local weights if available, otherwise pull from HuggingFace
LOCAL_MODEL="${PROJECT_ROOT}/models/stable-video-diffusion-img2vid-xt"
if [ -d "$LOCAL_MODEL" ]; then
    MODEL_PATH="$LOCAL_MODEL"
else
    MODEL_PATH="stabilityai/stable-video-diffusion-img2vid-xt"
fi

# Select GPU: override with CUDA_VISIBLE_DEVICES=1 bash scripts/run_train.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline
export TORCHELASTIC_ENABLE_FILE_BASED_ERRORS=1

accelerate launch \
    --config_file "${PROJECT_ROOT}/configs/accelerate_config.yaml" \
    "${PROJECT_ROOT}/src/train.py" \
    --pretrained_model "$MODEL_PATH" \
    --metadata_csv "${PROJECT_ROOT}/data/metadata.csv" \
    --output_dir "${PROJECT_ROOT}/checkpoints" \
    --epochs 100 \
    --batch_size 1 \
    --grad_accum 4 \
    --lr 1e-4 \
    --lr_physics_mlp 5e-4 \
    --weight_decay 0.01 \
    --warmup_steps 500 \
    --lora_rank 32 \
    --lora_alpha 32 \
    --lambda_monotonic 0.05 \
    --lambda_dynamics 0.05 \
    --physics_warmup_epoch 10 \
    --physics_ramp_epochs 5 \
    --lambda_disentangle 0.01 \
    --lambda_contrastive 0.01 \
    --lambda_recon 1.0 \
    --lambda_ssim 0.5 \
    --minsnr_gamma 5.0 \
    --noise_aug 0.02 \
    --cfg_dropout 0.1 \
    --crop_width 736 \
    --crop_height 184 \
    --output_width 0 \
    --output_height 0 \
    --resize_factor 0.25 \
    --num_frames 30 \
    --clips_per_sample 3 \
    --data_fraction ${DATA_FRACTION:-1.0} \
    --num_workers 4 \
    --log_every 10 \
    --save_every_epoch 5 \
    --use_wandb \
    --wandb_project physdiff-polish \
    --sample_every_epoch 5 \
    --sample_rpms "10,20,30,40" \
    --sample_steps 25 \
    --cfg_scale 3.0 \
    --eval_every_epoch 5 \
    --num_val_samples 9 \
    --seed 42 \
    "$@" 2>&1 | tee "${PROJECT_ROOT}/training.log"
