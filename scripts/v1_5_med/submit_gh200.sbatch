#!/bin/bash
#SBATCH -A naiss2026-4-1438-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -J llava-med-1.5
#SBATCH --exclude=n150
#SBATCH -o /nobackup/proj/disk/naiss2026-4-1438/personal/%u/experiments/llava-med-1.5/logs/%x-%j.out

set -euo pipefail

# Generic single-node Arrhenius GH200 launcher for LLaVA-Med v1.5 (Mistral-7B-Instruct-v0.2 + CLIP-336).
# Ensure the Slurm log directory exists before the first submission:
#   mkdir -p "/nobackup/proj/disk/naiss2026-4-1438/personal/${USER}/experiments/llava-med-1.5/logs"
#
# Usage:
#   # 1. Build aarch64 GH200 env (1 GPU is enough):
#   STAGE=setup_env sbatch --gpus-per-node=1 -c 16 --mem=64G -t 01:00:00 -J lm15-env scripts/v1_5_med/submit_gh200.sbatch
#
#   # 2. Stage 1 pretraining (4x GH200, global BS = 32 * 2 * 4 = 256):
#   STAGE=pretrain sbatch -J lm15-s1 scripts/v1_5_med/submit_gh200.sbatch
#
#   # 3. Stage 2 full fine-tuning (4x GH200, global BS = 16 * 2 * 4 = 128):
#   STAGE=finetune sbatch -J lm15-s2 scripts/v1_5_med/submit_gh200.sbatch
#
#   # 4. Stage 2 LoRA fine-tuning (4x GH200, global BS = 16 * 2 * 4 = 128):
#   STAGE=finetune_lora sbatch -J lm15-s2-lora scripts/v1_5_med/submit_gh200.sbatch

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-/home/${USER}/code/LLaVA}}"
cd "${REPO_ROOT}"

source scripts/v1_5_med/env.sh

STAGE="${STAGE:-pretrain}"
echo "[slurm] host=$(hostname) arch=$(uname -m) job=${SLURM_JOB_ID:-local} port=${MASTER_PORT} stage=${STAGE}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

case "${STAGE}" in
    setup_env)
        bash scripts/v1_5_med/setup_env.sh
        ;;
    pretrain)
        bash scripts/v1_5_med/pretrain.sh
        ;;
    finetune)
        bash scripts/v1_5_med/finetune.sh
        ;;
    finetune_lora)
        bash scripts/v1_5_med/finetune_lora.sh
        ;;
    *)
        echo "[slurm] Unknown STAGE=${STAGE}. Expected: setup_env | pretrain | finetune | finetune_lora" >&2
        exit 1
        ;;
esac
