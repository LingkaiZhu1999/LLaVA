#!/bin/bash
set -euo pipefail

# Stage 1: Biomedical Concept Alignment (LLaVA-Med v1.5 style: Mistral-7B-Instruct-v0.2 + CLIP-ViT-L/14-336)
# Trains ONLY the 2-layer MLP multimodal projector; keeps both CLIP and Mistral frozen.
# Keep global batch size = per_device_train_batch_size * gradient_accumulation_steps * num_gpus = 256.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

# Auto-activate project environment if available and not already active
if [[ -d "${ENV_PREFIX}" ]]; then
    if [[ -d "${ENV_PREFIX}/conda-meta" ]] && command -v conda >/dev/null 2>&1; then
        if [[ "${CONDA_PREFIX:-}" != "${ENV_PREFIX}" ]]; then
            # shellcheck disable=SC1091
            set +u
            source "$(conda info --base)/etc/profile.d/conda.sh"
            conda activate "${ENV_PREFIX}"
            set -u
        fi
    elif [[ -f "${ENV_PREFIX}/bin/activate" ]] && [[ "${VIRTUAL_ENV:-}" != "${ENV_PREFIX}" ]]; then
        # shellcheck disable=SC1091
        set +u
        source "${ENV_PREFIX}/bin/activate"
        set -u
    fi
fi

MODEL_PATH=${MODEL_PATH:-"mistralai/Mistral-7B-Instruct-v0.2"}
VISION_TOWER=${VISION_TOWER:-"openai/clip-vit-large-patch14-336"}
DATA_PATH=${DATA_PATH:-"${DATA_ROOT}/llava15/llava_med_alignment_465k.json"}
IMAGE_FOLDER=${IMAGE_FOLDER:-"${DATA_ROOT}/images"}
OUTPUT_DIR=${OUTPUT_DIR:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-pretrain"}

DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-"./scripts/zero2.json"}
ATTN_IMPL=${ATTN_IMPL:-"flash_attention_2"}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-32}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-2}
SAVE_STEPS=${SAVE_STEPS:-500}
REPORT_TO=${REPORT_TO:-"wandb"}

deepspeed --master_port "${MASTER_PORT}" llava/train/train.py \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --attn_implementation "${ATTN_IMPL}" \
    --model_name_or_path "${MODEL_PATH}" \
    --cache_dir "${HF_HUB_CACHE}" \
    --version plain \
    --data_path "${DATA_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --vision_tower "${VISION_TOWER}" \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --bf16 True \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 1 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit 1 \
    --learning_rate 1e-3 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to "${REPORT_TO}"
