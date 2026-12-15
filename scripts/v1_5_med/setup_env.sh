#!/bin/bash
set -euo pipefail

# Sets up the per-architecture LLaVA-Med Python environment under:
#   /nobackup/proj/disk/naiss2026-4-1438/personal/$USER/envs/llava-med/.venv-$(uname -m)
#
# Run on a GH200 GPU compute node (aarch64) to create the training env:
#   mkdir -p /nobackup/proj/disk/naiss2026-4-1438/personal/$USER/experiments/llava-med-1.5/logs
#   STAGE=setup_env sbatch --gpus-per-node=1 -c 16 --mem=64G -t 01:00:00 -J lm15-env scripts/v1_5_med/submit_gh200.sbatch
# Or on the login node (x86_64) for lightweight data prep / CPU/L40 tests:
#   INSTALL_FLASH_ATTN=0 bash scripts/v1_5_med/setup_env.sh
#
# Optional overrides:
#   PYTHON_VERSION=3.10          (default: 3.10 on x86_64, 3.11 on aarch64)
#   INSTALL_FLASH_ATTN=1|0       (default: 1; if 0, launch training with ATTN_IMPL=sdpa)
#   TORCH_VERSION=2.6.0          (aarch64 PyTorch version)
#   TORCHVISION_VERSION=0.21.0   (aarch64 TorchVision version)
#   TORCH_INDEX_URL=...          (default on aarch64: https://download.pytorch.org/whl/cu126)
#   CUDA_MODULE=...              (optional Lmod module for nvcc when compiling flash-attn)
#   MAX_JOBS=4                   (parallel jobs for flash-attn compilation; keep <=4 for 64GB RAM)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [[ "${ARCH}" == "aarch64" ]]; then
    PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
else
    PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
fi
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-1}"
MAX_JOBS="${MAX_JOBS:-4}"
TORCH_VERSION="${TORCH_VERSION:-2.6.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.21.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
CUDA_MODULE="${CUDA_MODULE:-}"

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup_env] ERROR: uv not found on PATH (${PATH})." >&2
    exit 1
fi

echo "[setup_env] Arch:       ${ARCH}"
echo "[setup_env] Repo root:  ${REPO_ROOT}"
echo "[setup_env] Env prefix: ${ENV_PREFIX} (python ${PYTHON_VERSION})"
echo "[setup_env] UV cache:   ${UV_CACHE_DIR}"
echo "[setup_env] HF_HOME:    ${HF_HOME}"

if [[ ! -d "${ENV_PREFIX}" ]]; then
    uv venv --python "${PYTHON_VERSION}" --seed --prompt "llava-med-${ARCH}" "${ENV_PREFIX}"
else
    echo "[setup_env] venv already exists at ${ENV_PREFIX}, reusing."
fi

set +u
# shellcheck disable=SC1091
source "${ENV_PREFIX}/bin/activate"
set -u

cd "${REPO_ROOT}"

if [[ "${ARCH}" == "aarch64" ]]; then
    # PyTorch 2.1.2 has no CUDA aarch64 wheels; install pinned CUDA 12.6 aarch64 PyTorch
    # compatible with NVIDIA GH200 (Hopper sm_90), plus binary-wheel-friendly dependencies.
    uv pip install --index-url "${TORCH_INDEX_URL}" \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"
    uv pip install --no-upgrade \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
        "setuptools" "wheel" "psutil" "ninja" "packaging" \
        "transformers==4.37.2" "tokenizers==0.15.1" "sentencepiece>=0.2.0" \
        "huggingface-hub==0.25.2" "accelerate==0.27.2" "peft==0.8.2" "deepspeed>=0.14.0" \
        "einops==0.6.1" "einops-exts==0.0.4" "timm==0.6.13" \
        "numpy<2" "pyarrow<19" "scikit-learn" "pillow" "shortuuid" "requests" "httpx==0.24.0" \
        "pydantic" "markdown2[all]" "fastapi" "uvicorn" "gradio==4.16.0" "gradio_client==0.8.1" \
        "wandb"
    uv pip install --no-deps -e .
else
    # Single-pass install on x86_64 so unpinned deps in pyproject.toml cannot upgrade pins
    uv pip install \
        "setuptools" "wheel" "psutil" \
        "peft==0.8.2" "bitsandbytes==0.43.1" "numpy<2" "pyarrow<19" "huggingface-hub==0.25.2" \
        -e ".[train]"
fi

if [[ "${INSTALL_FLASH_ATTN}" == "1" ]]; then
    if [[ -n "${CUDA_MODULE}" ]] && command -v module >/dev/null 2>&1; then
        set +u
        module load "${CUDA_MODULE}"
        set -u
    fi
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "[setup_env] WARNING: nvcc not found on PATH; flash-attn source build may fail. Set CUDA_MODULE=... or use INSTALL_FLASH_ATTN=0 with ATTN_IMPL=sdpa." >&2
    fi
    if [[ "${ARCH}" == "aarch64" ]]; then
        # Restrict compilation to Hopper (GH200 sm_90) to avoid OOM and 1h timeouts
        export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-90}"
        export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
    fi
    echo "[setup_env] Installing flash-attn (MAX_JOBS=${MAX_JOBS}, archs=${FLASH_ATTN_CUDA_ARCHS:-default})..."
    MAX_JOBS="${MAX_JOBS}" uv pip install --no-build-isolation "flash-attn"
fi

echo "[setup_env] Running import smoke test..."
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN}" python -c "
import os, torch, transformers, peft, deepspeed, timm
from llava.model import LlavaMistralForCausalLM, LlavaLlamaForCausalLM
from llava.conversation import conv_templates
from llava.mm_utils import load_image_rgb
assert 'mistral_instruct' in conv_templates and 'llava_med_mistral' in conv_templates
if os.environ.get('INSTALL_FLASH_ATTN') == '1':
    import flash_attn
    print('flash_attn:', flash_attn.__version__)
print('OK:', torch.__version__, 'cuda_avail=', torch.cuda.is_available(), transformers.__version__, peft.__version__, deepspeed.__version__)
"

echo "[setup_env] Done. Activate with:"
echo "  source scripts/v1_5_med/env.sh && source \"\${ENV_PREFIX}/bin/activate\""
