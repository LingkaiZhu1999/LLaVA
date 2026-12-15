#!/bin/bash
set -euo pipefail

# End-to-end multi-GPU Medical VQA Benchmark Evaluation (VQA-RAD, SLAKE-EN, PathVQA)
# Evaluates both Stage-2 Full and Stage-2 LoRA-merged Mistral-7B checkpoints with greedy decoding.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/env.sh"

# Auto-activate project environment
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
    echo "[eval] ERROR: NUM_GPUS=${NUM_GPUS} exceeds available GPUs (${#GPU_IDS[@]}: ${GPU_IDS[*]})" >&2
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
BASE_MODEL=${BASE_MODEL:-"mistralai/Mistral-7B-Instruct-v0.2"}

FULL_CKPT=${FULL_CKPT:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b"}
LORA_CKPT=${LORA_CKPT:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora"}
LORA_MERGED_CKPT=${LORA_MERGED_CKPT:-"${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora-merged"}

EVAL_ROOT=${EVAL_ROOT:-"${EXP_ROOT}/eval"}
BENCH_DIR="${EVAL_ROOT}/benchmarks"
mkdir -p "${BENCH_DIR}"

if [[ ! -f "${FULL_CKPT}/config.json" ]]; then
    echo "[eval] ERROR: Missing full checkpoint at ${FULL_CKPT}" >&2
    exit 1
fi

is_complete_hf_ckpt() {
    local d="$1"
    [[ -f "${d}/config.json" ]] && {
        [[ -f "${d}/model.safetensors" ]] || [[ -f "${d}/model.safetensors.index.json" ]] || [[ -f "${d}/pytorch_model.bin" ]] || [[ -f "${d}/pytorch_model.bin.index.json" ]]
    }
}

echo "[eval] Preparing VQA-RAD, SLAKE-EN, and PathVQA eval question & GT files..."
for ds in vqa_rad slake pathvqa; do
    mkdir -p "${BENCH_DIR}/${ds}"
    if [[ ! -f "${BENCH_DIR}/${ds}/test_questions.jsonl" ]] || [[ ! -f "${BENCH_DIR}/${ds}/test_gt.jsonl" ]]; then
        python "${REPO_ROOT}/scripts/v1_5_med/prepare_med_data.py" \
            --input "${DATA_ROOT}/vqa/${ds}/test.json" \
            --format llava_med \
            --image-folder "${DATA_ROOT}/vqa/${ds}/images" \
            --output "${BENCH_DIR}/${ds}/test_llava15.json" \
            --export-eval-questions "${BENCH_DIR}/${ds}/test_questions.jsonl" \
            --export-eval-gt "${BENCH_DIR}/${ds}/test_gt.jsonl"
    fi
done

if ! is_complete_hf_ckpt "${LORA_MERGED_CKPT}"; then
    if [[ ! -f "${LORA_CKPT}/adapter_config.json" ]]; then
        echo "[eval] ERROR: Missing LoRA checkpoint at ${LORA_CKPT}" >&2
        exit 1
    fi
    tmp_merge="${LORA_MERGED_CKPT}.tmp.$$"
    rm -rf "${tmp_merge}"
    echo "[eval] Merging LoRA checkpoint -> ${LORA_MERGED_CKPT} (dtype=${DTYPE})..."
    python "${REPO_ROOT}/scripts/merge_lora_weights.py" \
        --model-path "${LORA_CKPT}" \
        --model-base "${BASE_MODEL}" \
        --save-model-path "${tmp_merge}" \
        --dtype "${DTYPE}"
    rm -rf "${LORA_MERGED_CKPT}"
    mv "${tmp_merge}" "${LORA_MERGED_CKPT}"
else
    echo "[eval] Reusing complete merged LoRA checkpoint at ${LORA_MERGED_CKPT}"
fi

run_model_eval() {
    local tag="$1"
    local ckpt="$2"
    local out_dir="${EVAL_ROOT}/${tag}"
    mkdir -p "${out_dir}"

    for ds in vqa_rad slake pathvqa; do
        local q_file="${BENCH_DIR}/${ds}/test_questions.jsonl"
        local gt_file="${BENCH_DIR}/${ds}/test_gt.jsonl"
        local img_dir="${DATA_ROOT}/vqa/${ds}/images"
        local pred_file="${out_dir}/${ds}_preds.jsonl"
        local metrics_file="${out_dir}/${ds}_metrics.json"

        echo "[eval] === ${tag} on ${ds} (${NUM_GPUS} GPUs: ${GPU_IDS[*]:0:${NUM_GPUS}}, greedy, ${DTYPE}, ${CONV_MODE}) ==="
        ACTIVE_PIDS=()
        for idx in $(seq 0 $((NUM_GPUS - 1))); do
            CUDA_VISIBLE_DEVICES="${GPU_IDS[$idx]}" python -m llava.eval.model_vqa_loader \
                --model-path "${ckpt}" \
                --question-file "${q_file}" \
                --image-folder "${img_dir}" \
                --answers-file "${out_dir}/${ds}_chunk${idx}.jsonl" \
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
            echo "[eval] ERROR: Worker failed on ${tag}/${ds}" >&2
            exit 1
        fi

        local pred_tmp="${pred_file}.tmp.$$"
        : > "${pred_tmp}"
        for idx in $(seq 0 $((NUM_GPUS - 1))); do
            cat "${out_dir}/${ds}_chunk${idx}.jsonl" >> "${pred_tmp}"
            rm -f "${out_dir}/${ds}_chunk${idx}.jsonl"
        done
        mv "${pred_tmp}" "${pred_file}"

        python -m llava.eval.eval_med_vqa \
            --gt "${gt_file}" \
            --pred "${pred_file}" \
            --output "${metrics_file}"
    done
}

run_model_eval "mistral-7b-full" "${FULL_CKPT}"
run_model_eval "mistral-7b-lora-merged" "${LORA_MERGED_CKPT}"

echo "[eval] === Consolidated Summary Table ==="
EVAL_ROOT="${EVAL_ROOT}" python - << 'EOF'
import json
import os
import pathlib

eval_root = pathlib.Path(os.environ["EVAL_ROOT"])
models = ["mistral-7b-full", "mistral-7b-lora-merged"]
datasets = ["vqa_rad", "slake", "pathvqa"]

rows = {}
print(f"{'Model':<24} {'Dataset':<10} {'Closed Acc':>12} {'Open Recall':>12} {'Open F1':>10} {'Open EM':>10}")
print("-" * 82)
for m in models:
    rows[m] = {}
    for ds in datasets:
        s = json.loads((eval_root / m / f"{ds}_metrics.json").read_text())["summary"]
        rows[m][ds] = s
        print(
            f"{m:<24} {ds:<10} {s['closed_accuracy']*100:>11.2f}% "
            f"{s['open_token_recall']*100:>11.2f}% "
            f"{s['open_token_f1']*100:>9.2f}% "
            f"{s['open_exact_match']*100:>9.2f}%"
        )

out_path = eval_root / "summary.json"
out_path.write_text(json.dumps(rows, indent=2))
print(f"\nSaved consolidated summary -> {out_path}")
EOF
