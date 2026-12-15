# LLaVA-Med v1.5 Training & Evaluation Summary (NAISS Arrhenius GH200)

> **Status:** All three core training stages (**Stage 1 Alignment**, **Stage 2 Full Instruction Tuning**, and **Stage 2 LoRA Instruction Tuning**) have **completed cleanly (`ExitCode 0:0`)** on 4× NVIDIA GH200 GPUs. **Downstream medical VQA / chatbot evaluation has not been executed yet** (`${EXP_ROOT}/eval/` does not exist); ready-to-run evaluation commands are documented in Section 5.

---

## 1. Executive Summary

This report summarizes the reproduction and HPC adaptation of **LLaVA-Med v1.5** (`mistralai/Mistral-7B-Instruct-v0.2` + frozen `openai/clip-vit-large-patch14-336` + 2-layer GELU MLP projector + `--image_aspect_ratio pad`) on NAISS Arrhenius (`aarch64` GH200 compute nodes).

### Architecture Specification
Verified from the saved checkpoint `config.json` and `adapter_config.json` files:

| Component | Configuration |
|---|---|
| **LLM Backbone** | `mistralai/Mistral-7B-Instruct-v0.2` (`LlavaMistralForCausalLM`, `model_type: llava_mistral`, 32 layers, `hidden_size=4096`, `intermediate_size=14336`, 32 Q / 8 KV heads GQA, `rope_theta=1e6`, `vocab_size=32000`, `tokenizer_model_max_length=2048`, `bfloat16`) |
| **Vision Encoder (Frozen)** | `openai/clip-vit-large-patch14-336` (`mm_vision_select_layer=-2`, `mm_vision_select_feature=patch`, `mm_hidden_size=1024`, `image_aspect_ratio=pad`, `mm_patch_merge_type=flat`, `mm_use_im_start_end=false`, `mm_use_im_patch_token=false`) |
| **Multimodal Projector** | `mlp2x_gelu` (`1024 → 4096 → 4096`, GELU activation) |
| **Stage 2 LoRA Adapter** | `peft_type=LORA`, `r=128`, `lora_alpha=256`, `lora_dropout=0.05`, `bias="none"`, targeting all 7 Mistral linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) + trainable `mm_projector` (`mm_projector_lr=2e-5`) |
| **Prompt Templates** | Stage 1: `plain` · Stage 2: `mistral_instruct` (matching `microsoft/llava-med-v1.5-mistral-7b`) |

### Overall Training Outcomes
- **Stage 1 (Job `6628577`)** trained the randomly initialized `mlp2x_gelu` projector on **464,895** PMC biomedical image-caption pairs (1 epoch, 1,816 steps, global BS 256) in **6h 00m 46s** (`train_runtime: 21,645.90 s`), converging from `6.7554` to `1.5196` (average `train_loss: 1.6034`) — **3.7% faster** and with lower average loss than the prior Vicuna-7B Stage 1 baseline (`1.6365`, `22,472.68 s`).
- **Stage 2 Full (Job `6684216`)** fine-tuned both the MLP projector and all 7B Mistral parameters on **56,210** biomedical instruction conversations (3 epochs, 1,317 steps, global BS 128, ZeRO-3) in **2h 14m 50s** (`train_runtime: 8,089.58 s`), achieving average `train_loss: 0.4697` and final-step loss `0.1037`.
- **Stage 2 LoRA (Job `6677621`)** fine-tuned LoRA adapters (`r=128, α=256`) + MLP projector on the same **56,210** conversations (3 epochs, 1,317 steps, global BS 128, ZeRO-2) in **2h 03m 11s** (`train_runtime: 7,391.03 s`), running **8.6% faster** with **18× smaller** checkpoint storage (`6.0 GB` vs. `110 GB`), achieving average `train_loss: 0.4862` and final-step loss `0.2082`.
- **Key Observation:** Both Stage 2 runs show pronounced epoch-boundary loss drops at epochs 1→2 and 2→3 (most notably in Full fine-tuning, reaching `0.1037` by epoch 3), signaling multi-epoch memorization on 56K samples. Benchmark evaluation on VQA-RAD, SLAKE-EN, PathVQA, and QA-50 is required to compare generalization between Full and LoRA.

---

## 2. Environment & Infrastructure Summary

### Hardware & Cluster Configuration
- **Cluster:** NAISS Arrhenius (`-A naiss2026-4-1438-gpu`, `-p gpu`, `--exclude=n150`)
- **Architecture:** `x86_64` login nodes; `aarch64` GPU compute nodes with **4× NVIDIA GH200 120GB** (`97,871 MiB` HBM3 reported by `nvidia-smi` per GPU), 32 CPU cores, 128 GB host RAM per training job
- **Storage Isolation (`scripts/v1_5_med/env.sh`):** All environments, HF/Torch/Triton/DeepSpeed/W&B caches, checkpoints, and `TMPDIR` are redirected off `$HOME` to `/nobackup/proj/disk/naiss2026-4-1438/personal/lingkai/` and `/nobackup/proj/disk/naiss2026-4-1438/shared/huggingface`.

### Software Stack (Verified from Env Build Job `6628273`)
Built on node `n578` (`COMPLETED` in `00:01:10`, `ExitCode 0:0`, log: `logs/lm15-env-6628273.out`) at `/nobackup/proj/disk/naiss2026-4-1438/personal/lingkai/envs/llava-med/.venv-aarch64`:

| Package / Runtime | Verified Version | Notes |
|---|---|---|
| Python | `3.11.17` | Managed via `uv` (`aarch64`) |
| PyTorch / TorchVision | `2.6.0+cu126` / `0.21.0` | CUDA 12.6 aarch64 wheels; NCCL `2.21.5+cuda12.6` |
| Attention Backend | PyTorch native `sdpa` | Built with `INSTALL_FLASH_ATTN=0`, trained with `--attn_implementation sdpa` (`bf16` + `tf32`) |
| Transformers / Tokenizers | `4.37.2` / `0.15.1` | Pinned for LLaVA v1.5 compatibility |
| PEFT / Accelerate / HF Hub | `0.8.2` / `0.27.2` / `0.25.2` | LoRA & distributed launcher |
| DeepSpeed | `0.20.3` | Built from source on GH200 |
| Safetensors / NumPy / Pillow | `0.8.0` / `1.26.4` / `10.4.0` | `numpy<2` pin enforced |
| W&B / LLaVA | `0.31.3` / `1.2.2.post1` | Editable install from `/home/lingkai/code/LLaVA` |

### Codebase Adaptation & Compatibility Fixes (`main`)
Three commits were applied on `main` to achieve clean, reproducible GH200 execution:
1. **`13987ba`** — Initial LLaVA-Med v1.5 Mistral-7B & NAISS Arrhenius HPC adaptation: `scripts/v1_5_med/` (`env.sh`, `setup_env.sh`, `submit_gh200.sbatch`, `pretrain.sh`, `finetune.sh`, `finetune_lora.sh`, `prepare_med_data.py`), `llava/eval/eval_med_vqa.py`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for PyTorch 2.6 compatibility with `transformers==4.37.2` / DeepSpeed checkpoints, and code-review fixes.
2. **`2ef4c3f`** — DeepSpeed ≥ 0.15 ZeRO-2/3 `no_sync()` fix in `llava/train/llava_trainer.py`: `LLaVATrainer.create_accelerator_and_postprocess()` overrides `self.accelerator.no_sync` to a no-op context manager when DeepSpeed is enabled, avoiding `DeepSpeedEngine.no_sync()` runtime errors under ZeRO-2/3 since DeepSpeed handles gradient accumulation internally.
3. **`a819342`** — ZeRO-3 integer bucket & dtype fix: set `stage3_prefetch_bucket_size` to integer `15099494` in `scripts/zero3.json` and explicitly cast `mm_projector` to `compute_dtype` (`bfloat16`) in `llava/train/train.py` for ZeRO-3 mixed-precision stability.

---

## 3. Dataset Summary

### Biomedical Pretraining & Instruction-Tuning Corpora
Training images were rebuilt from the NIH PMC Cloud Service bucket (`s3://pmc-oa-opendata`, inventory `2026-12-02T01-00Z`) and verified via `PIL.Image.open(...).convert('RGB')`. Overall training image yield was **524,250 / 527,321 (99.42%, ~58.4 GB)**. Conversion to LLaVA 1.5 format (`llava15/convert_stats.json`) dropped **0** samples across all datasets:

| Stage / File (`${DATA_ROOT}/llava15/`) | Source (`filtered/`) | Released | Usable / Converted | Dropped (Convert) | Image Folder |
|---|---|---:|---:|---:|---|
| **Stage 1:** `llava_med_alignment_465k.json` | `llava_med_alignment_500k.json` | 467,710 | **464,895** (99.40%) | 0 | `images/` |
| **Stage 2:** `llava_med_instruct_60kim_56210.json` | `llava_med_instruct_60k_inline_mention_withimage.json` | 56,708 (raw 60k-IM) | **56,210** | 0 | `images/` |
| **Stage 3 (Ready):** `vqa_rad_train.json` | `vqa/vqa_rad/train.json` | 1,797 | **1,797** (100%) | 0 | `vqa/vqa_rad/images/` |

### Medical VQA & Chatbot Evaluation Benchmarks
All VQA images are verified decodable with PIL (`${DATA_ROOT}/vqa/` and `${DATA_ROOT}/eval_images/`):

| Benchmark | Source | Train | Val | **Test / Eval** | Paper Test (Tab. 3) | Test CLOSED (Yes/No) | Test OPEN |
|---|---|---:|---:|---:|---:|---:|---:|
| **VQA-RAD** | Official OSF (`VQA_RAD Dataset Public.json`, 315 imgs) | 1,797 | — | **451** | 451 | 272 (251) | 179 |
| **SLAKE-EN** | HF `BoKelvin/SLAKE@a9083ce` (`q_lang == en`) | 4,919 | 1,053 | **1,061** | 1,061 | 416 (355) | 645 |
| **PathVQA** | HF `flaviagiammarino/path-vqa@1685832` (4,288 unique imgs) | 19,654 | 6,259 | **6,719** | 6,761* | 3,362 (3,362) | 3,357 |
| **QA-50** | `filtered/llava_med_eval_qa50_qa.jsonl` (49/50 imgs, 98.0%) | — | — | **189** | 193† | — | 189 (open chatbot) |

<sub>*HF PathVQA deduplicates `(image, question, answer)` triplets and lowercases text (−42 test QA vs. original paper). †1 of 50 QA-50 PMC figures (`18318598_pmed-0050054-g001`, PMC2270292) is absent from the PMC bucket (−4 questions).</sub>

---

## 4. Quantitative Training Results

### 4.1 Master Run Comparison (All 4× GH200, `bf16` + `tf32`)

| Run | Slurm Job (Node) | Backbone / Mode | DeepSpeed / Attn | Data (Epochs) | Global BS | Peak LR (Sched) | Steps | Slurm Walltime | `train_runtime` | Throughput (samp/s · step/s) | Avg `train_loss` | Final Step Loss | Artifact Size |
|---|---|---|---|---|---:|---|---:|---|---|---|---:|---:|---:|
| **Stage 1 (Mistral-7B)** | `6628577` (`n170`) | Mistral-7B-Instruct-v0.2 (`mm_projector` only) | ZeRO-2 / SDPA | 464,895 (1 ep) | 256 (`32×2×4`) | `1e-3` (cos, 3% wm) | 1,816 | `06:02:41` | `21,645.90 s` | `21.477` · `0.084` | **1.6034** | **1.5196** | `161 MB` |
| **Stage 2 Full (Mistral-7B)** | `6684216` (`n422`) | Mistral-7B + `mm_projector` (all params) | ZeRO-3 / SDPA | 56,210 (3 ep) | 128 (`16×2×4`) | `2e-5` (cos, 3% wm) | 1,317 | `02:17:27` | `8,089.58 s` | `20.845` · `0.163` | **0.4697** | **0.1037** | `110 GB`* |
| **Stage 2 LoRA (Mistral-7B)** | `6677621` (`n483`) | LoRA `r=128, α=256` + `mm_projector` | ZeRO-2 / SDPA | 56,210 (3 ep) | 128 (`16×2×4`) | `2e-4` / proj `2e-5` | 1,317 | `02:05:09` | `7,391.03 s` | `22.816` · `0.178` | **0.4862** | **0.2082** | `6.0 GB` |
| *Ref: Stage 1 (Vicuna-7B)* | `6455447` | *LLaVA-1.5 Vicuna-7B (`llava_llama`, legacy env)* | *ZeRO-2* | *464,895 (1 ep)* | *256* | *`1e-3` (cos, 3% wm)* | *1,816* | *~`06:16`* | *`22,472.68 s`* | *`20.687` · `0.081`* | *1.6365* | *1.5694* | — |

<sub>*`llava-med-v1.5-mistral-7b` is 110 GB because `checkpoint-1317/` retains DeepSpeed ZeRO-3 optimizer/sharded states (~95 GB) alongside the ~15 GB final safetensors weights. All jobs exited with `ExitCode 0:0`.</sub>

### 4.2 W&B Tracking & Checkpoint Artifacts

| Run | W&B Run Name & URL | Checkpoint Directory (`${CHECKPOINT_ROOT}/`) |
|---|---|---|
| **Stage 1 (Mistral)** | `stage1_mistral7b_pmc465k_bs256_lr1e-3`<br>https://forge.coreweave.com/wandb/lingkai1999-chalmers-university-of-technology/llava-med-1.5/runs/mff8vt5q | `llava-med-v1.5-mistral-7b-pretrain/` (`161 MB`, contains `mm_projector.bin`) |
| **Stage 2 Full** | `stage2_mistral7b_60kim_bs128_lr2e-5_3ep`<br>https://forge.coreweave.com/wandb/lingkai1999-chalmers-university-of-technology/llava-med-1.5/runs/fqn8nxi6 | `llava-med-v1.5-mistral-7b/` (`110 GB`, standalone `LlavaMistralForCausalLM`) |
| **Stage 2 LoRA** | `stage2_mistral7b_lora_60kim_bs128_lr2e-4_3ep`<br>https://forge.coreweave.com/wandb/lingkai1999-chalmers-university-of-technology/llava-med-1.5/runs/8nt4dq8z | `llava-med-v1.5-mistral-7b-lora/` (`6.0 GB`, PEFT LoRA + `non_lora_trainables.bin`) |
| *Ref: Stage 1 (Vicuna)* | `stage1_llava15-7b_pmc465k_v1_bs256_lr1e-3_1ep`<br>https://wandb.ai/lingkai1999-chalmers-university-of-technology/llava-med-1.5/runs/1u5mxql1 | *(prior baseline run)* |

### 4.3 Stage 1 Alignment Loss Trajectory (Job `6628577`)
Extracted from `llava-med-v1.5-mistral-7b-pretrain/trainer_state.json` (`total_flos: 1.211e+19`, avg `11.92 s/step`):

| Step | Epoch | Learning Rate | Loss (Mistral-7B) | Notes |
|---:|---:|---:|---:|---|
| 1 | 0.00 | `1.82e-5` | `6.7554` | Random MLP projector init |
| 5 | 0.00 | `9.09e-5` | `3.6066` | Rapid early projector alignment |
| 10 | 0.01 | `1.82e-4` | `2.0877` | Down `4.67` nats in 10 steps |
| 55 | 0.03 | `1.00e-3` | `1.8574` | End of 3% linear warmup (peak LR) |
| 500 | 0.28 | `8.51e-4` | `1.6247` | Steady visual-concept alignment |
| 1,000 | 0.55 | `4.43e-4` | `1.5698` | Mid-cosine decay |
| 1,500 | 0.83 | `7.74e-5` | `1.6291` | Batch-to-batch caption variance (~1.52–1.63) |
| **1,816** | **1.00** | **`0.00`** | **`1.5196`** | Final step · **Overall avg `train_loss`: `1.6034`** |

**Comparison vs. Prior Vicuna-7B Stage 1 (`6455447`):**
- Vicuna-7B started at step 1 loss `1.9844` (initialized from pretrained LLaVA-1.5 weights) and finished at step 1,816 loss `1.5694` (avg `1.6365`, `22,472.68 s`, `20.687 samp/s`).
- Mistral-7B started from a randomly initialized projector (`6.7554`), surpassed Vicuna's warmup loss by step 15 (`1.8084`), finished at `1.5196` (avg `1.6034`), and ran **3.7% faster** (`21,645.90 s`, `21.477 samp/s`). *(Note: Mistral and Vicuna use distinct 32k SentencePiece tokenizers, so absolute NLL values are directional rather than strictly identical across tokenizers.)*

### 4.4 Stage 2 Instruction Tuning: Full (`6684216`) vs. LoRA (`6677621`)
Extracted from both `trainer_state.json` files (3 epochs, `1,317` steps, ~`439` steps/epoch, `group_by_modality_length=True`):

| Milestone | Step | Epoch | Full LR | **Full Loss** | LoRA LR | **LoRA Loss** | Delta (Full − LoRA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start | 1 | 0.00 | `5.00e-7` | `1.5141` | `5.00e-6` | `1.5140` | `+0.0001` |
| Early Warmup | 10 | 0.02 | `5.00e-6` | `0.8933` | `5.00e-5` | `0.8916` | `+0.0017` |
| Peak LR (3% warmup) | 40 | 0.09 | `2.00e-5` | `0.8817` | `2.00e-4` | `0.7555` | `+0.1262` |
| Mid Epoch 1 | 220 | 0.50 | `1.90e-5` | `0.8604` | `1.90e-4` | `0.7452` | `+0.1152` |
| End Epoch 1 | 439 | 1.00 | `1.56e-5` | `0.7801` | `1.56e-4` | `0.7060` | `+0.0741` |
| *Start Epoch 2 (+2 steps)* | *441* | *1.00* | *`1.55e-5`* | *`0.5278`* | *`1.55e-4`* | *`0.5393`* | *`−0.0115`* |
| Mid Epoch 2 | 660 | 1.50 | `1.05e-5` | `0.4201` | `1.05e-4` | `0.4776` | `−0.0575` |
| End Epoch 2 | 878 | 2.00 | `5.29e-6` | `0.3911` | `5.29e-5` | `0.4538` | `−0.0627` |
| *Start Epoch 3 (+2 steps)* | *880* | *2.00* | *`5.24e-6`* | *`0.1589`* | *`5.24e-5`* | *`0.2559`* | *`−0.0970`* |
| Mid Epoch 3 | 1,100 | 2.50 | `1.39e-6` | `0.1040` | `1.39e-5` | `0.1940` | `−0.0900` |
| **Final Step** | **1,317** | **3.00** | **`0.00`** | **`0.1037`** | **`0.00`** | **`0.2082`** | **`−0.1045`** |
| **Overall Avg `train_loss`** | **1–1,317** | **3.00** | — | **`0.4697`** | — | **`0.4862`** | **`−0.0165`** |

**Diagnostic Observations:**
1. **Faster Epoch-1 Fit with LoRA:** On unseen Epoch-1 data, LoRA (`lr=2e-4`) converged faster than Full (`lr=2e-5`), reaching `0.7060` vs. `0.7801` by step 439.
2. **Multi-Epoch Memorization Signature:** Immediately after repeating the 56,210-example training set at Epoch 2 (step 439→441) and Epoch 3 (step 878→880), loss dropped sharply in both runs (`0.7801→0.5278` and `0.3911→0.1589` for Full; `0.7060→0.5393` and `0.4538→0.2559` for LoRA). Full fine-tuning memorized significantly further (`0.1037` vs. `0.2082`). Because `--evaluation_strategy no` and `--save_total_limit 1` kept only the Epoch-3 checkpoint, downstream VQA evaluation is essential to check whether LoRA's regularization yields better zero-shot generalization than Full Epoch 3.
3. **Throughput & FLOP Accounting:** LoRA under ZeRO-2 achieved `22.816 samples/s` (`5.61 s/step`, `total_flos: 3.475e+18`), outperforming Full under ZeRO-3 (`20.845 samples/s`, `6.14 s/step`). *(Note: `trainer_state.json` for Stage 2 Full logs `total_flos: 2.678e+14` — a known Hugging Face Trainer accounting artifact when parameters are sharded by DeepSpeed ZeRO-3, not actual compute.)*

---

## 5. Evaluation Status & Ready-to-Run Pipeline

### Current Evaluation Status
- **Completed Evaluations:** **None** (no `${EXP_ROOT}/eval/` directory or metric JSON files exist yet).
- **Pending Benchmarks:** Zero-shot evaluation of both **Stage 2 Full** (`llava-med-v1.5-mistral-7b`) and **Stage 2 LoRA** (`llava-med-v1.5-mistral-7b-lora` / merged) on:
  - **VQA-RAD** (451 test QA: 272 CLOSED / 179 OPEN)
  - **SLAKE-EN** (1,061 test QA: 416 CLOSED / 645 OPEN)
  - **PathVQA** (6,719 test QA: 3,362 CLOSED / 3,357 OPEN)
  - **QA-50** (189 open-ended biomedical chatbot questions across 49 images)

### Step 1: Merge LoRA Weights into a Standalone Checkpoint
*(Alternative: pass `--model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora" --model-base mistralai/Mistral-7B-Instruct-v0.2` directly to `model_vqa_loader`; merging once is cleaner and faster for multi-benchmark sweeps.)*

```bash
cd /home/lingkai/code/LLaVA
source scripts/v1_5_med/env.sh
source "${ENV_PREFIX}/bin/activate"

python scripts/merge_lora_weights.py \
    --model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora" \
    --model-base mistralai/Mistral-7B-Instruct-v0.2 \
    --save-model-path "${CHECKPOINT_ROOT}/llava-med-v1.5-mistral-7b-lora-merged" \
    --dtype bf16
```

### Step 2: Export VQA Test Sets (`conversatons` → Eval Question & GT JSONL)
`prepare_med_data.py` handles the legacy `conversatons` key typo, normalizes `<image>` tokens, and emits clean JSONL files compatible with `llava.eval.model_vqa_loader` and `llava.eval.eval_med_vqa`:

```bash
source scripts/v1_5_med/env.sh
source "${ENV_PREFIX}/bin/activate"

for ds in vqa_rad slake pathvqa; do
    python3 scripts/v1_5_med/prepare_med_data.py \
        --input "${DATA_ROOT}/vqa/${ds}/test.json" \
        --format llava_med \
        --image-folder "${DATA_ROOT}/vqa/${ds}/images" \
        --output "${DATA_ROOT}/vqa/${ds}/test_llava15.json" \
        --export-eval-questions "${DATA_ROOT}/vqa/${ds}/test_questions.jsonl" \
        --export-eval-gt "${DATA_ROOT}/vqa/${ds}/test_gt.jsonl"
done
```

### Step 3: Run Greedy Medical VQA Inference & Scoring (Full + LoRA-Merged)
Run on a GH200 GPU node (`--temperature 0 --conv-mode mistral_instruct` for deterministic, reproducible scores):

```bash
source scripts/v1_5_med/env.sh
source "${ENV_PREFIX}/bin/activate"
mkdir -p "${EXP_ROOT}/eval"

for model_tag in llava-med-v1.5-mistral-7b llava-med-v1.5-mistral-7b-lora-merged; do
    MODEL_DIR="${CHECKPOINT_ROOT}/${model_tag}"
    OUT_DIR="${EXP_ROOT}/eval/${model_tag}"
    mkdir -p "${OUT_DIR}"

    for ds in vqa_rad slake pathvqa; do
        python -m llava.eval.model_vqa_loader \
            --model-path "${MODEL_DIR}" \
            --question-file "${DATA_ROOT}/vqa/${ds}/test_questions.jsonl" \
            --image-folder "${DATA_ROOT}/vqa/${ds}/images" \
            --answers-file "${OUT_DIR}/${ds}_preds.jsonl" \
            --conv-mode mistral_instruct \
            --temperature 0 \
            --dtype bf16 \
            --max_new_tokens 128

        python -m llava.eval.eval_med_vqa \
            --gt "${DATA_ROOT}/vqa/${ds}/test_gt.jsonl" \
            --pred "${OUT_DIR}/${ds}_preds.jsonl" \
            --output "${OUT_DIR}/${ds}_metrics.json"
    done
done
```

**Scoring Metrics (`llava/eval/eval_med_vqa.py`):**
- **CLOSED:** Normalized exact match accuracy with leading `yes`/`no` polarity extraction for generative answers (and standalone phrase match for non-binary closed questions).
- **OPEN:** Multiset token **Recall** (primary LLaVA-Med open-ended metric), token **F1**, and normalized **Exact Match**.

### Step 4: QA-50 Biomedical Chatbot Inference (189 Questions)
> **Important schema note:** In `filtered/llava_med_eval_qa50_qa.jsonl`, each record's `"text"` field already ends with `\n<image>`, whereas `llava/eval/model_vqa_loader.py` unconditionally prepends `<image>\n` to `line["text"]`. Strip `<image>` first to prevent duplicate image tokens:

```bash
source scripts/v1_5_med/env.sh
source "${ENV_PREFIX}/bin/activate"

python3 -c '
import json, os
src = os.path.join(os.environ["DATA_ROOT"], "filtered/llava_med_eval_qa50_qa.jsonl")
dst = os.path.join(os.environ["DATA_ROOT"], "filtered/qa50_questions_clean.jsonl")
with open(src) as fin, open(dst, "w") as fout:
    for line in fin:
        r = json.loads(line)
        r["text"] = r["text"].replace("<image>", "").strip()
        fout.write(json.dumps(r) + "\n")
'

for model_tag in llava-med-v1.5-mistral-7b llava-med-v1.5-mistral-7b-lora-merged; do
    python -m llava.eval.model_vqa_loader \
        --model-path "${CHECKPOINT_ROOT}/${model_tag}" \
        --question-file "${DATA_ROOT}/filtered/qa50_questions_clean.jsonl" \
        --image-folder "${DATA_ROOT}/eval_images" \
        --answers-file "${EXP_ROOT}/eval/${model_tag}/qa50_preds.jsonl" \
        --conv-mode mistral_instruct \
        --temperature 0 \
        --dtype bf16 \
        --max_new_tokens 512
done
```

---

## 6. Key Engineering Lessons & Next Steps

### Engineering Lessons Learned
1. **GH200 (`aarch64`) + PyTorch 2.6 Ecosystem Compatibility:** Native `sdpa` on PyTorch `2.6.0+cu126` delivered strong Hopper throughput (`20.8–22.8 samples/s` across 4× GH200) without the brittle `flash-attn` compilation step. Three targeted patches (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, the DeepSpeed `no_sync()` override in `2ef4c3f`, and ZeRO-3 integer bucket size + `mm_projector` bf16 cast in `a819342`) were sufficient to bridge `transformers==4.37.2` with `deepspeed==0.20.3` and PyTorch 2.6.
2. **ZeRO-2 + LoRA Efficiency vs. ZeRO-3 Full:** On 120 GB GH200 GPUs, LoRA (`r=128, α=256`) with ZeRO-2 trained **8.6% faster** and used **18× less disk** than Full ZeRO-3 while avoiding ZeRO-3's ~95 GB optimizer-state checkpoint footprint.
3. **Disk Hygiene (`110 GB` Stage 2 Full Directory):** Most of `llava-med-v1.5-mistral-7b/` (`110 GB`) consists of DeepSpeed ZeRO-3 optimizer/sharded states inside `checkpoint-1317/` (~95 GB); the standalone inference weights at the directory root are ~15 GB. Once final inference is verified and no training resumption is needed, removing `checkpoint-1317/` from `llava-med-v1.5-mistral-7b/` (and `llava-med-v1.5-mistral-7b-lora/`) will reclaim ~100 GB on `/nobackup`.

### Recommended Next Steps
1. **Run Zero-Shot Evaluation Sweep (Immediate Priority):** Execute Steps 1–4 above via a single 1-GPU GH200 Slurm job to populate `${EXP_ROOT}/eval/` metrics for **VQA-RAD**, **SLAKE-EN**, **PathVQA**, and **QA-50** on both Full and LoRA-merged checkpoints, and compare against official `microsoft/llava-med-v1.5-mistral-7b` zero-shot numbers.
2. **Assess Overfitting / Epoch Selection:** If Epoch-3 Full shows lower zero-shot accuracy than LoRA (consistent with its `0.1037` final training loss), run a quick 1-epoch / 2-epoch Stage 2 ablation with a held-out validation split (`EVAL_DATA_PATH` created via `prepare_med_data.py --val-ratio 0.05`) and `--save_total_limit 3`.
3. **Stage 3 Downstream Fine-Tuning (Optional):** Fine-tune the winning Stage 2 checkpoint on `vqa_rad_train.json` (1,797 samples, already converted), `slake/train.json` (4,919 samples), and `pathvqa/train.json` (19,654 samples) with `PRETRAIN_ADAPTER=""` to measure supervised medical VQA performance.
4. **Reclaim Optimizer-State Storage:** After confirming inference loads cleanly from the root safetensors weights, delete `checkpoint-1317/` inside `llava-med-v1.5-mistral-7b/` to free ~95 GB.
