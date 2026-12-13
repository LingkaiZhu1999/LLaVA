#!/usr/bin/env python3
"""
Convert and validate biomedical datasets into LLaVA-Med v1.5 training/evaluation JSON(L) format.

Supported input formats (--format):
  - llava_med : LLaVA-Med alignment / instruct JSON or JSONL (handles legacy 'conversatons' typo)
  - vqa_rad   : VQA-RAD JSON (image_name, question, answer, answer_type)
  - slake     : SLAKE JSON (img_name, question, answer, answer_type, q_lang)
  - pathvqa   : PathVQA JSON / JSONL / CSV (image, question, answer, answer_type)
  - caption   : Generic {image, caption} JSON / JSONL / CSV -> Stage-1 alignment JSON
  - vqa       : Generic {image, question, answer[, answer_type]} JSON / JSONL / CSV -> Stage-2 instruct JSON

Features:
  - Normalizes <image> placement so it appears exactly once at the start of the first human turn
  - Drops empty/malformed samples (prevents zero-length assertions in modality_lengths sampler)
  - Optionally checks image existence under --image-folder and skips missing files
  - Optionally splits into train/val JSON files (--val-ratio) for --eval_data_path
  - Optionally exports eval question/GT JSONL files compatible with llava.eval.model_vqa_loader & eval_med_vqa
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_CAPTION_PROMPTS = [
    "Describe this biomedical image concisely.",
    "Provide a concise biomedical description of the given image.",
    "Summarize the visual findings shown in this medical image.",
]


def load_records(input_path: str) -> List[Dict[str, Any]]:
    path = Path(input_path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "items", "annotations", "samples"):
            if key in data and isinstance(data[key], list):
                return data[key]
    raise ValueError(f"Unsupported JSON structure in {input_path}")


def normalize_conversations(
    convs: List[Dict[str, Any]], has_image: bool, allow_empty_prompt: bool = False
) -> Optional[List[Dict[str, str]]]:
    cleaned: List[Dict[str, str]] = []
    for turn_idx, turn in enumerate(convs):
        role = str(turn.get("from", "")).strip().lower()
        if role in ("human", "user"):
            role = "human"
        elif role in ("gpt", "assistant", "bot"):
            role = "gpt"
        else:
            return None
        val = str(turn.get("value", "")).strip()
        if not val:
            return None
        # Strip any stray <image> tokens; we re-insert cleanly once on turn 0 if has_image
        val = val.replace("<image>", "").strip()
        if not val and not (allow_empty_prompt and has_image and role == "human" and turn_idx == 0):
            return None
        cleaned.append({"from": role, "value": val})

    # Ensure conversation starts with human and alternates human/gpt with at least 1 full pair
    if cleaned and cleaned[0]["from"] != "human":
        cleaned = cleaned[1:]
    if len(cleaned) < 2:
        return None
    if len(cleaned) % 2 == 1:
        cleaned = cleaned[:-1]
    for i, turn in enumerate(cleaned):
        expected = "human" if i % 2 == 0 else "gpt"
        if turn["from"] != expected:
            return None

    if has_image:
        cleaned[0]["value"] = f"<image>\n{cleaned[0]['value']}" if cleaned[0]["value"] else "<image>"
    return cleaned


def convert_record(
    rec: Dict[str, Any],
    idx: int,
    fmt: str,
    rng: random.Random,
    lang: str,
    allow_empty_prompt: bool = False,
) -> Optional[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
    """Return (llava_train_sample, optional_eval_gt_sample) or None to skip."""
    if fmt == "llava_med":
        convs = rec.get("conversations") or rec.get("conversatons")
        if not isinstance(convs, list):
            return None
        image = rec.get("image")
        has_image = image is not None and str(image).strip() != ""
        norm = normalize_conversations(convs, has_image=has_image, allow_empty_prompt=allow_empty_prompt)
        if norm is None:
            return None
        sample: Dict[str, Any] = {
            "id": str(rec.get("id", f"med_{idx:07d}")),
            "conversations": norm,
        }
        if has_image:
            sample["image"] = str(image).strip()
        eval_sample = None
        if has_image and len(norm) == 2:
            q_text = norm[0]["value"].replace("<image>", "").strip()
            a_text = norm[1]["value"].strip()
            a_type = str(rec.get("answer_type", "")).strip().upper()
            eval_sample = {
                "question_id": rec.get("id", rec.get("qid", idx)),
                "image": sample["image"],
                "text": q_text,
                "answer": a_text,
                "answer_type": a_type or ("CLOSED" if a_text.lower() in ("yes", "no") else "OPEN"),
            }
        return sample, eval_sample

    if fmt == "caption":
        image = rec.get("image") or rec.get("img") or rec.get("image_path") or rec.get("file_name")
        caption = rec.get("caption") or rec.get("text") or rec.get("report")
        if not image or not caption or not str(caption).strip():
            return None
        prompt = rng.choice(DEFAULT_CAPTION_PROMPTS)
        sample = {
            "id": str(rec.get("id", f"cap_{idx:07d}")),
            "image": str(image).strip(),
            "conversations": [
                {"from": "human", "value": f"<image>\n{prompt}"},
                {"from": "gpt", "value": str(caption).strip()},
            ],
        }
        return sample, None

    if fmt == "slake":
        q_lang = str(rec.get("q_lang", "en")).strip().lower()
        if lang and q_lang != lang.lower():
            return None
        image = rec.get("img_name") or rec.get("image")
        question = rec.get("question")
        answer = rec.get("answer")
        answer_type = str(rec.get("answer_type", "")).strip().upper()
        qid = rec.get("qid", idx)
    elif fmt == "vqa_rad":
        image = rec.get("image_name") or rec.get("image")
        question = rec.get("question")
        answer = rec.get("answer")
        answer_type = str(rec.get("answer_type", "")).strip().upper()
        qid = rec.get("qid", idx)
    elif fmt in ("pathvqa", "vqa"):
        image = rec.get("image") or rec.get("img_name") or rec.get("image_name")
        question = rec.get("question")
        answer = rec.get("answer")
        answer_type = str(rec.get("answer_type", "")).strip().upper()
        if not answer_type and answer is not None:
            answer_type = "CLOSED" if str(answer).strip().lower() in ("yes", "no") else "OPEN"
        qid = rec.get("question_id", rec.get("qid", rec.get("id", idx)))
    else:
        raise ValueError(f"Unknown format: {fmt}")

    if not image or question is None or answer is None:
        return None
    q_str = str(question).replace("<image>", "").strip()
    a_str = str(answer).strip()
    if not q_str or not a_str:
        return None

    sample = {
        "id": str(qid),
        "image": str(image).strip(),
        "conversations": [
            {"from": "human", "value": f"<image>\n{q_str}"},
            {"from": "gpt", "value": a_str},
        ],
    }
    eval_sample = {
        "question_id": qid,
        "image": str(image).strip(),
        "text": q_str,
        "answer": a_str,
        "answer_type": answer_type or ("CLOSED" if a_str.lower() in ("yes", "no") else "OPEN"),
    }
    return sample, eval_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert biomedical datasets into LLaVA-Med JSON format.")
    parser.add_argument("--input", required=True, help="Input JSON, JSONL, or CSV file.")
    parser.add_argument(
        "--format",
        required=True,
        choices=["llava_med", "vqa_rad", "slake", "pathvqa", "caption", "vqa"],
        help="Source dataset format.",
    )
    parser.add_argument("--output", required=True, help="Output LLaVA training JSON path.")
    parser.add_argument("--image-folder", default=None, help="Optional root folder to verify image files exist.")
    parser.add_argument("--skip-missing-images", action="store_true", help="Drop records whose image file is missing.")
    parser.add_argument("--lang", default="en", help="Language filter for SLAKE (default: en; '' for all).")
    parser.add_argument("--val-ratio", type=float, default=0.0, help="Optional held-out validation split ratio (0..1).")
    parser.add_argument("--val-output", default=None, help="Output path for validation JSON (used if --val-ratio > 0).")
    parser.add_argument(
        "--export-eval-questions",
        default=None,
        help="Optional JSONL path for llava.eval.model_vqa_loader (--question-file).",
    )
    parser.add_argument(
        "--export-eval-gt",
        default=None,
        help="Optional JSONL path for ground-truth answers (llava/eval/eval_med_vqa.py --gt).",
    )
    parser.add_argument(
        "--export-eval-split",
        default="auto",
        choices=["auto", "val", "all"],
        help="Which split to export for --export-eval-* (auto = val when --val-ratio > 0 else all).",
    )
    parser.add_argument(
        "--allow-empty-prompt",
        action="store_true",
        help="Allow bare '<image>' human turn 0 (useful for Stage-1 plain caption alignment).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for prompt sampling and val splitting.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    records = load_records(args.input)

    samples: List[Dict[str, Any]] = []
    eval_samples: List[Optional[Dict[str, Any]]] = []
    skipped_malformed = 0
    skipped_missing_img = 0

    for idx, rec in enumerate(records):
        res = convert_record(
            rec, idx, args.format, rng, args.lang, allow_empty_prompt=args.allow_empty_prompt
        )
        if res is None:
            skipped_malformed += 1
            continue
        sample, eval_sample = res
        if args.image_folder and "image" in sample:
            img_path = os.path.join(args.image_folder, sample["image"])
            if not os.path.isfile(img_path):
                if args.skip_missing_images:
                    skipped_missing_img += 1
                    continue
                raise FileNotFoundError(f"Missing image: {img_path} (pass --skip-missing-images to drop)")
        samples.append(sample)
        eval_samples.append(eval_sample)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    val_indices: set = set()
    if args.val_ratio > 0.0:
        if not (0.0 < args.val_ratio < 1.0):
            raise ValueError("--val-ratio must be strictly between 0 and 1.")
        # Group by image path (or sample id for text-only) to prevent image-level leakage
        groups: Dict[str, List[int]] = {}
        for i, s in enumerate(samples):
            key = s.get("image") or f"__id__{s['id']}_{i}"
            groups.setdefault(key, []).append(i)
        group_keys = list(groups.keys())
        rng.shuffle(group_keys)
        val_group_count = max(1, int(round(len(group_keys) * args.val_ratio)))
        for gk in group_keys[:val_group_count]:
            val_indices.update(groups[gk])

        train_samples = [s for i, s in enumerate(samples) if i not in val_indices]
        val_samples = [s for i, s in enumerate(samples) if i in val_indices]

        val_out = Path(args.val_output) if args.val_output else out_path.with_name(f"{out_path.stem}_val{out_path.suffix}")
        val_out.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(train_samples, f, indent=2, ensure_ascii=False)
        with val_out.open("w", encoding="utf-8") as f:
            json.dump(val_samples, f, indent=2, ensure_ascii=False)
        print(f"Wrote {len(train_samples)} train samples ({len(group_keys) - val_group_count} images/groups) -> {out_path}")
        print(f"Wrote {len(val_samples)} val samples ({val_group_count} images/groups)   -> {val_out}")
    else:
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)
        print(f"Wrote {len(samples)} samples -> {out_path}")

    export_mode = args.export_eval_split
    if export_mode == "auto":
        export_mode = "val" if args.val_ratio > 0.0 else "all"
    if export_mode == "val":
        if not val_indices:
            raise ValueError("--export-eval-split val requires --val-ratio > 0.")
        export_eval = [ev for i, ev in enumerate(eval_samples) if i in val_indices and ev is not None]
    else:
        export_eval = [ev for ev in eval_samples if ev is not None]

    if args.export_eval_questions:
        q_path = Path(args.export_eval_questions)
        q_path.parent.mkdir(parents=True, exist_ok=True)
        with q_path.open("w", encoding="utf-8") as f:
            for item in export_eval:
                f.write(
                    json.dumps(
                        {
                            "question_id": item["question_id"],
                            "image": item["image"],
                            "text": item["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"Wrote {len(export_eval)} eval questions ({export_mode}) -> {q_path}")

    if args.export_eval_gt:
        gt_path = Path(args.export_eval_gt)
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        with gt_path.open("w", encoding="utf-8") as f:
            for item in export_eval:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Wrote {len(export_eval)} eval GT records ({export_mode}) -> {gt_path}")

    print(
        f"Summary: total_in={len(records)}, kept={len(samples)}, "
        f"skipped_malformed={skipped_malformed}, skipped_missing_images={skipped_missing_img}"
    )


if __name__ == "__main__":
    main()
