#!/bin/bash
# Shared environment paths for LLaVA-Med on NAISS Arrhenius HPC.
# Uses /nobackup/proj/disk/naiss2026-4-1438/personal/$USER and shared/huggingface
# so environments, checkpoints, caches, and temp files never touch $HOME.

export PROJ_ROOT="${PROJ_ROOT:-/nobackup/proj/disk/naiss2026-4-1438}"
export PERSONAL_ROOT="${PERSONAL_ROOT:-${PROJ_ROOT}/personal/${USER}}"
export ARCH="$(uname -m)"

# Match existing per-arch uv convention (.venv-x86_64 on login, .venv-aarch64 on GH200)
export ENVS_DIR="${ENVS_DIR:-${PERSONAL_ROOT}/envs}"
export ENV_PREFIX="${ENV_PREFIX:-${ENVS_DIR}/llava-med/.venv-${ARCH}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${ENVS_DIR}/uv-cache-${ARCH}}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${ENVS_DIR}/uv-python-${ARCH}}"

# Add per-arch local binaries (e.g., uv on aarch64) if present
if [[ -d "${ENVS_DIR}/bin-${ARCH}" ]]; then
    export PATH="${ENVS_DIR}/bin-${ARCH}:${PATH}"
fi

# Data, checkpoints, and experiment logs
export DATA_ROOT="${DATA_ROOT:-${PERSONAL_ROOT}/data/llava_med}"
export EXP_ROOT="${EXP_ROOT:-${PERSONAL_ROOT}/experiments/llava-med-1.5}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${EXP_ROOT}/checkpoints}"
export CACHE_ROOT="${CACHE_ROOT:-${PERSONAL_ROOT}/cache}"
export TMPDIR="${TMPDIR:-${PERSONAL_ROOT}/tmp}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"

# Reuse shared Hugging Face cache (token + pre-cached CLIP/LLaVA models)
export HF_HOME="${HF_HOME:-${PROJ_ROOT}/shared/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"

# Redirect all other ML / compiler / Python caches off $HOME
export TORCH_HOME="${TORCH_HOME:-${CACHE_ROOT}/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${CACHE_ROOT}/pip}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${CACHE_ROOT}/conda_pkgs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}/xdg}"
export WANDB_DIR="${WANDB_DIR:-${EXP_ROOT}/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${CACHE_ROOT}/wandb}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-${CACHE_ROOT}/wandb_config}"
export DEEPSPEED_CACHE_DIR="${DEEPSPEED_CACHE_DIR:-${CACHE_ROOT}/deepspeed}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${CACHE_ROOT}/torch_extensions}"

# PyTorch 2.6+ compatibility for trusted local transformers==4.37.2 / DeepSpeed checkpoints
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"

# Avoid crashing non-interactive Slurm jobs if W&B credentials are not configured
if [[ -z "${WANDB_API_KEY:-}" ]] && [[ ! -f "${HOME}/.netrc" ]]; then
    export WANDB_MODE="${WANDB_MODE:-offline}"
fi

# Per-job DeepSpeed master port to prevent collisions on shared nodes
export MASTER_PORT="${MASTER_PORT:-$((29500 + (${SLURM_JOB_ID:-$$} % 20000)))}"

mkdir -p \
    "${ENVS_DIR}/llava-med" \
    "${UV_CACHE_DIR}" \
    "${UV_PYTHON_INSTALL_DIR}" \
    "${EXP_ROOT}/logs" \
    "${CHECKPOINT_ROOT}" \
    "${TMPDIR}" \
    "${TORCH_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${PIP_CACHE_DIR}" \
    "${CONDA_PKGS_DIRS}" \
    "${XDG_CACHE_HOME}" \
    "${WANDB_DIR}" \
    "${WANDB_CACHE_DIR}" \
    "${WANDB_CONFIG_DIR}" \
    "${DEEPSPEED_CACHE_DIR}" \
    "${TORCH_EXTENSIONS_DIR}"
