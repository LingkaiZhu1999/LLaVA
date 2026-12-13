#!/bin/bash
set -euo pipefail

# Stage 2 (LoRA): Biomedical Instruction Tuning with LoRA + Trainable MLP Projector
# Defaults to DeepSpeed ZeRO-2 (faster and cleaner than ZeRO-3 for 7B LoRA on 120 GB GH200;
# override with DEEPSPEED_CONFIG=./scripts/zero3.json for lower-VRAM GPUs).
# Keep global batch size = per_device_train_batch_size * gradient_accumulation_steps * num_gpus = 128
# (or 32-64 for smaller downstream medical VQA datasets).
#
# After training, merge LoRA weights into a standalone checkpoint with:
#   source scripts/v1_5_med/env.sh
#   python scripts/merge_lora_weights.py \
#       --model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora" \
#       --model-base mistralai/Mistral-7B-Instruct-v0.2 \
#       --save-model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-merged"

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
PRETRAIN_ADAPTER=${PRETRAIN_ADAPTER:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-pretrain/mm_projector.bin"}
DATA_PATH=${DATA_PATH:-"${DATA_ROOT}/llava15/llava_med_instruct_60kim_56210.json"}
EVAL_DATA_PATH=${EVAL_DATA_PATH:-""}
IMAGE_FOLDER=${IMAGE_FOLDER:-"${DATA_ROOT}/images"}
OUTPUT_DIR=${OUTPUT_DIR:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora"}
PROMPT_VERSION=${PROMPT_VERSION:-"mistral_instruct"}

DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-"./scripts/zero2.json"}
ATTN_IMPL=${ATTN_IMPL:-"flash_attention_2"}
NUM_EPOCHS=${NUM_EPOCHS:-3}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-16}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-2}
GROUP_BY_MODALITY_LENGTH=${GROUP_BY_MODALITY_LENGTH:-True}
REPORT_TO=${REPORT_TO:-"wandb"}

EXTRA_ARGS=()
if [[ -n "${PRETRAIN_ADAPTER}" ]]; then
    EXTRA_ARGS+=(--pretrain_mm_mlp_adapter "${PRETRAIN_ADAPTER}")
fi
if [[ -n "${EVAL_DATA_PATH}" ]]; then
    EXTRA_ARGS+=(--eval_data_path "${EVAL_DATA_PATH}" --evaluation_strategy "${EVAL_STRATEGY:-epoch}")
else
    EXTRA_ARGS+=(--evaluation_strategy "no")
fi

deepspeed --master_port "${MASTER_PORT}" llava/train/train.py \
    --lora_enable True --lora_r 128 --lora_alpha 256 --mm_projector_lr 2e-5 \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --attn_implementation "${ATTN_IMPL}" \
    --model_name_or_path "${MODEL_PATH}" \
    --cache_dir "${HF_HUB_CACHE}" \
    --version "${PROMPT_VERSION}" \
    --data_path "${DATA_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --vision_tower "${VISION_TOWER}" \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length "${GROUP_BY_MODALITY_LENGTH}" \
    --bf16 True \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs "${NUM_EPOCHS}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --save_strategy "epoch" \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to "${REPORT_TO}" \
    "${EXTRA_ARGS[@]}"
