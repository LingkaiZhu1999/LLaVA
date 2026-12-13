# LLaVA-Med v1.5 Training & Evaluation Guide (NAISS Arrhenius HPC)

These scripts adapt LLaVA v1.5 for **LLaVA-Med v1.5** (`mistralai/Mistral-7B-Instruct-v0.2` + frozen `openai/clip-vit-large-patch14-336` + `mlp2x_gelu` + `--image_aspect_ratio pad`) using your project storage on `/nobackup/proj/disk/naiss2026-4-1438` (never writing large files to `$HOME`).

## Storage Layout (Configured in `env.sh`)

```text
/nobackup/proj/disk/naiss2026-4-1438/
├── shared/huggingface/                           # Shared HF cache & token (CLIP-336 already cached)
└── personal/$USER/
    ├── envs/
    │   ├── llava-med/.venv-aarch64               # GH200 training env (build on GPU node)
    │   ├── llava-med/.venv-x86_64                # Login-node env (optional, data/eval)
    │   ├── uv-cache-{aarch64,x86_64}/
    │   └── uv-python-{aarch64,x86_64}/
    ├── data/llava_med/
    │   ├── images/                               # 524K verified PMC figures
    │   ├── llava15/
    │   │   ├── llava_med_alignment_465k.json     # Default Stage 1 data
    │   │   └── llava_med_instruct_60kim_56210.json # Default Stage 2 data
    │   └── vqa/{vqa_rad,slake,pathvqa}/          # Medical VQA benchmarks
    ├── experiments/llava-med-1.5/
    │   ├── checkpoints/                          # Stage 1, Stage 2 (full / LoRA / merged)
    │   ├── logs/                                 # Slurm stdout logs
    │   └── wandb/                                # W&B run logs
    ├── cache/                                    # Torch, Triton, DeepSpeed, pip, XDG caches
    └── tmp/                                      # TMPDIR
```

## 1. Create the Per-Architecture Environment

Arrhenius login nodes are `x86_64` while `gpu` compute nodes are `aarch64` (**NVIDIA GH200 120GB**). Build the GH200 training environment on a GPU node via Slurm:

```bash
# Ensure Slurm log directory exists before the first sbatch
mkdir -p "/nobackup/proj/disk/naiss2026-4-1438/personal/${USER}/experiments/llava-med-1.5/logs"

# Build aarch64 GH200 environment under personal/$USER/envs/llava-med/.venv-aarch64
STAGE=setup_env sbatch --gpus-per-node=1 -c 16 --mem=64G -t 01:00:00 -J lm15-env \
    scripts/v1_5_med/submit_gh200.sbatch

# Optional: skip flash-attn compilation and use PyTorch native SDPA (launch training with ATTN_IMPL=sdpa)
INSTALL_FLASH_ATTN=0 STAGE=setup_env sbatch --gpus-per-node=1 -c 8 --mem=32G -t 00:30:00 -J lm15-env \
    scripts/v1_5_med/submit_gh200.sbatch

# Optional: lightweight x86_64 env on login node (skip flash-attn compile)
INSTALL_FLASH_ATTN=0 bash scripts/v1_5_med/setup_env.sh
```

Activate in interactive shells:
```bash
source scripts/v1_5_med/env.sh
source "${ENV_PREFIX}/bin/activate"
```

## 2. Running Stage 1 & Stage 2 on 4x GH200

Defaults already match 4x GH200 (`pretrain.sh`: `32 x 2 x 4 = 256`; `finetune.sh` / `finetune_lora.sh`: `16 x 2 x 4 = 128`) and point to your existing `llava15/` JSONs and `images/`:

```bash
# Stage 1: Biomedical Concept Alignment (trains only mm_projector)
STAGE=pretrain sbatch -J lm15-s1 scripts/v1_5_med/submit_gh200.sbatch

# Stage 2 (Full): End-to-End Biomedical Instruction Tuning
STAGE=finetune sbatch -J lm15-s2 scripts/v1_5_med/submit_gh200.sbatch

# Stage 2 (LoRA): Mistral LoRA + Trainable MLP Projector
STAGE=finetune_lora sbatch -J lm15-s2-lora scripts/v1_5_med/submit_gh200.sbatch
```

> **Optional overrides:**
> - Attention backend: `ATTN_IMPL=sdpa` (if built with `INSTALL_FLASH_ATTN=0`; default is `flash_attention_2`).
> - Medical system prompt: `PROMPT_VERSION=llava_med_mistral STAGE=finetune sbatch ...` (default is `mistral_instruct`, matching `microsoft/llava-med-v1.5-mistral-7b`).
> - Held-out validation loss: `EVAL_DATA_PATH=... STAGE=finetune sbatch ...`
> - Stage 3 downstream medical VQA (VQA-RAD / SLAKE / PathVQA): set `MODEL_PATH="${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b"` and `PRETRAIN_ADAPTER=""`.

## 3. Data Conversion & Medical VQA Evaluation

Use [prepare_med_data.py](./prepare_med_data.py) to convert/split custom datasets (image-grouped to prevent leakage) or export eval JSONL files for VQA-RAD / SLAKE / PathVQA, and [eval_med_vqa.py](../../llava/eval/eval_med_vqa.py) to score predictions:

```bash
source scripts/v1_5_med/env.sh

# Export VQA-RAD test questions & GT JSONL (or SLAKE / PathVQA)
python3 scripts/v1_5_med/prepare_med_data.py \
    --input "${DATA_ROOT}/vqa/vqa_rad/test.json" \
    --format llava_med \
    --image-folder "${DATA_ROOT}/vqa/vqa_rad/images" \
    --output "${DATA_ROOT}/vqa/vqa_rad/test_llava15.json" \
    --export-eval-questions "${DATA_ROOT}/vqa/vqa_rad/test_questions.jsonl" \
    --export-eval-gt "${DATA_ROOT}/vqa/vqa_rad/test_gt.jsonl"

# Merge LoRA checkpoint into a standalone LlavaMistralForCausalLM checkpoint
python scripts/merge_lora_weights.py \
    --model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora" \
    --model-base mistralai/Mistral-7B-Instruct-v0.2 \
    --save-model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-merged"

# Run greedy VQA inference (temperature=0 for reproducible benchmark scores)
python -m llava.eval.model_vqa_loader \
    --model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b" \
    --question-file "${DATA_ROOT}/vqa/vqa_rad/test_questions.jsonl" \
    --image-folder "${DATA_ROOT}/vqa/vqa_rad/images" \
    --answers-file "${EXP_ROOT}/eval/vqa_rad_preds.jsonl" \
    --conv-mode mistral_instruct \
    --temperature 0

# Score closed accuracy + open token recall / F1 / EM
python -m llava.eval.eval_med_vqa \
    --gt "${DATA_ROOT}/vqa/vqa_rad/test_gt.jsonl" \
    --pred "${EXP_ROOT}/eval/vqa_rad_preds.jsonl" \
    --output "${EXP_ROOT}/eval/vqa_rad_metrics.json"
```
