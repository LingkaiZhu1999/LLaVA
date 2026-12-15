#!/bin/bash
set -euo pipefail

# Multi-GPU Zero-Shot OmniMedVQA Evaluation for Stage-2 Full and Stage-2 LoRA-merged checkpoints.
# Usage:
#   STAGE=eval_omnimedvqa sbatch -t 02:00:00 -J lm15-eval-omni scripts/v1_5_med/submit_gh200.sbatch
# Optional overrides:
#   OMNI_SPLIT=2k|full   (default: full = 17,662 test questions; 2k = 2,000 stratified)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [[ -d "${ENV_PREFIX}" ]] && [[ -f "${ENV_PREFIX}/bin/activate" ]] && [[ "${VIRTUAL_ENV:-}" != "${ENV_PREFIX}" ]]; then
    set +u
    # shellcheck disable=SC1091
    source "${ENV_PREFIX}/bin/activate"
    set -u
fi

# Respect Slurm-assigned CUDA_VISIBLE_DEVICES rather than assuming 0..N-1
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
    GPU_COUNT=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 1)
    GPU_IDS=()
    for ((i = 0; i < GPU_COUNT; i++)); do
        GPU_IDS+=("${i}")
    done
fi
NUM_GPUS=${NUM_GPUS:-${#GPU_IDS[@]}}
if (( NUM_GPUS < 1 || NUM_GPUS > ${#GPU_IDS[@]} )); then
    echo "[eval_omnimedvqa] ERROR: NUM_GPUS=${NUM_GPUS} exceeds available GPUs (${#GPU_IDS[@]}: ${GPU_IDS[*]})" >&2
    exit 1
fi

ACTIVE_PIDS=()
cleanup_workers() {
    local pid
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        kill "${pid}" 2>/dev/null || true
    done
}
trap cleanup_workers EXIT INT TERM

CONV_MODE=${CONV_MODE:-"mistral_instruct"}
DTYPE=${DTYPE:-"bf16"}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}
OMNI_SPLIT=${OMNI_SPLIT:-"full"}
BASE_MODEL=${BASE_MODEL:-"mistralai/Mistral-7B-Instruct-v0.2"}

OMNI_ROOT=${OMNI_ROOT:-"${PERSONAL_ROOT}/data/omnimedvqa"}
FULL_CKPT=${FULL_CKPT:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b"}
LORA_CKPT=${LORA_CKPT:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora"}
LORA_MERGED_CKPT=${LORA_MERGED_CKPT:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora-merged"}
EVAL_ROOT=${EVAL_ROOT:-"${EXP_ROOT}/eval"}

if [[ "${OMNI_SPLIT}" == "2k" ]]; then
    Q_FILE="${OMNI_ROOT}/eval/omnimedvqa_test_2k_questions.jsonl"
    GT_FILE="${OMNI_ROOT}/eval/omnimedvqa_test_2k_gt.jsonl"
    TAG_SUFFIX="omnimedvqa_2k"
else
    Q_FILE="${OMNI_ROOT}/eval/omnimedvqa_test_questions.jsonl"
    GT_FILE="${OMNI_ROOT}/eval/omnimedvqa_test_gt.jsonl"
    TAG_SUFFIX="omnimedvqa_full"
fi
IMG_DIR="${OMNI_ROOT}/images"

if [[ ! -f "${Q_FILE}" ]] || [[ ! -f "${GT_FILE}" ]]; then
    echo "[eval_omnimedvqa] Missing ${Q_FILE}; run STAGE=prepare_omnimedvqa first." >&2
    exit 1
fi

if [[ ! -f "${FULL_CKPT}/config.json" ]]; then
    echo "[eval_omnimedvqa] ERROR: Missing full checkpoint at ${FULL_CKPT}" >&2
    exit 1
fi

is_complete_hf_ckpt() {
    local d="$1"
    [[ -f "${d}/config.json" ]] && {
        [[ -f "${d}/model.safetensors" ]] || [[ -f "${d}/model.safetensors.index.json" ]] || [[ -f "${d}/pytorch_model.bin" ]] || [[ -f "${d}/pytorch_model.bin.index.json" ]]
    }
}

if ! is_complete_hf_ckpt "${LORA_MERGED_CKPT}"; then
    if [[ ! -f "${LORA_CKPT}/adapter_config.json" ]]; then
        echo "[eval_omnimedvqa] ERROR: Missing LoRA checkpoint at ${LORA_CKPT}" >&2
        exit 1
    fi
    tmp_merge="${LORA_MERGED_CKPT}.tmp.$$"
    rm -rf "${tmp_merge}"
    echo "[eval_omnimedvqa] Merging LoRA checkpoint -> ${LORA_MERGED_CKPT} (dtype=${DTYPE})..."
    python "${REPO_ROOT}/scripts/merge_lora_weights.py" \
        --model-path "${LORA_CKPT}" \
        --model-base "${BASE_MODEL}" \
        --save-model-path "${tmp_merge}" \
        --dtype "${DTYPE}"
    rm -rf "${LORA_MERGED_CKPT}"
    mv "${tmp_merge}" "${LORA_MERGED_CKPT}"
fi

run_omni_eval() {
    local tag="$1"
    local ckpt="$2"
    local out_dir="${EVAL_ROOT}/${tag}"
    mkdir -p "${out_dir}"

    local pred_file="${out_dir}/${TAG_SUFFIX}_preds.jsonl"
    local metrics_file="${out_dir}/${TAG_SUFFIX}_metrics.json"

    echo "[eval_omnimedvqa] === ${tag} on ${TAG_SUFFIX} (${NUM_GPUS} GPUs: ${GPU_IDS[*]:0:${NUM_GPUS}}, greedy, ${DTYPE}) ==="
    ACTIVE_PIDS=()
    for idx in $(seq 0 $((NUM_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$idx]}" python -m llava.eval.model_vqa_loader \
            --model-path "${ckpt}" \
            --question-file "${Q_FILE}" \
            --image-folder "${IMG_DIR}" \
            --answers-file "${out_dir}/${TAG_SUFFIX}_chunk${idx}.jsonl" \
            --num-chunks "${NUM_GPUS}" \
            --chunk-idx "${idx}" \
            --conv-mode "${CONV_MODE}" \
            --temperature 0 \
            --max_new_tokens "${MAX_NEW_TOKENS}" \
            --dtype "${DTYPE}" &
        ACTIVE_PIDS+=($!)
    done

    local failed=0
    for pid in "${ACTIVE_PIDS[@]}"; do
        if ! wait "${pid}"; then
            failed=1
            cleanup_workers
            break
        fi
    done
    ACTIVE_PIDS=()
    if (( failed != 0 )); then
        echo "[eval_omnimedvqa] ERROR: Worker failed on ${tag}/${TAG_SUFFIX}" >&2
        exit 1
    fi

    local pred_tmp="${pred_file}.tmp.$$"
    : > "${pred_tmp}"
    for idx in $(seq 0 $((NUM_GPUS - 1))); do
        cat "${out_dir}/${TAG_SUFFIX}_chunk${idx}.jsonl" >> "${pred_tmp}"
        rm -f "${out_dir}/${TAG_SUFFIX}_chunk${idx}.jsonl"
    done
    mv "${pred_tmp}" "${pred_file}"

    python -m llava.eval.eval_omnimedvqa \
        --gt "${GT_FILE}" \
        --pred "${pred_file}" \
        --output "${metrics_file}"
}

run_omni_eval "mistral-7b-full" "${FULL_CKPT}"
run_omni_eval "mistral-7b-lora-merged" "${LORA_MERGED_CKPT}"
