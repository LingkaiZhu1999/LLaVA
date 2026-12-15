#!/usr/bin/env python3
"""
Download and prepare OmniMedVQA (mtybilly/OmniMedVQA-V2, 8 open-access modalities:
CT, Dermoscopy, Fundus, Microscopy, MRI, OCT, Ultrasound, X-Ray; 71,333 train / 17,662 test)
for BOTH:
  - Option 1: Zero-shot cross-modality MCQ evaluation (full 17.7K test + stratified 2K fast split)
  - Option 2: Balanced Stage-2 instruction-tuning mix with LLaVA-Med 60K-IM
              (70% shuffled MCQ + 30% short open-ended, strict 0% pixel-MD5 & byte-MD5 overlap with test)

Outputs under --output-root (default: $PERSONAL_ROOT/data/omnimedvqa):
  - images/<mod>/<md5>.jpg                              (deduplicated 8-bit RGB JPEGs)
  - eval/omnimedvqa_test_questions.jsonl                (all test MCQ questions)
  - eval/omnimedvqa_test_gt.jsonl                       (all test MCQ GT + modality/question_type)
  - eval/omnimedvqa_test_2k_questions.jsonl             (stratified 250/modality fast eval)
  - eval/omnimedvqa_test_2k_gt.jsonl
  - llava15/omnimedvqa_train_balanced.json              (modality-balanced Stage-2 train split)
  - llava15/omnimedvqa_train_full.json                  (all non-leaking train samples)
  - llava15/mix_llavamed60kim_omnimedvqa_train.json     (combined Stage-2 mix, relative to --mix-image-root)
  - llava15/stats.json
"""

import argparse
import collections
import hashlib
import io
import json
import math
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


LETTERS = ["A", "B", "C", "D"]
MCQ_INSTRUCTION = "Answer with the option's letter from the given choices directly."
OPEN_INSTRUCTION = "Answer the question using a single word or phrase."
_OPTION_REF_RE = re.compile(r"\b(following|choices?|options?|listed|above|below)\b", re.IGNORECASE)


def _clean_str(val: Any) -> str:
    """Safely convert Parquet values to clean strings without stringifying None/NaN."""
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val)
    for bad_tok in ("<image>", "</s>", "[/INST]"):
        s = s.replace(bad_tok, "")
    return s.strip()


def _save_rgb_jpeg(img_bytes: bytes, dst: Path) -> Tuple[bool, Optional[str]]:
    """Decode bytes with PIL, normalize 16-bit/float/RGBA, save atomically, and return (ok, pixel_md5)."""
    tmp = dst.with_name(f"{dst.stem}.tmp.{os.getpid()}.{threading.get_ident()}.jpg")
    try:
        with Image.open(io.BytesIO(img_bytes)) as img:
            if img.mode.startswith("I") or img.mode == "F":
                import numpy as np
                arr = np.array(img, dtype=np.float32)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                lo, hi = float(arr.min()), float(arr.max())
                if hi > lo:
                    arr = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0)
                else:
                    arr = np.zeros_like(arr)
                rgb = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
            elif img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = img.convert("RGB")

            h = hashlib.md5(rgb.tobytes())
            h.update(f"{rgb.size[0]}x{rgb.size[1]}".encode("ascii"))
            pixel_md5 = h.hexdigest()

            if not (dst.is_file() and dst.stat().st_size > 0):
                rgb.save(tmp, format="JPEG", quality=95)
                os.replace(tmp, dst)
        return True, pixel_md5
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False, None


def _format_mcq_prompt(question: str, choices: List[Tuple[str, str]]) -> str:
    lines = [question]
    for letter, text in choices:
        lines.append(f"{letter}. {text}")
    lines.append(MCQ_INSTRUCTION)
    return "\n".join(lines)


def _extract_choices(row: Dict[str, Any]) -> Tuple[List[str], Optional[int], str]:
    """Return (non_empty_choice_texts, gt_index, gt_text)."""
    raw_map = {}
    for letter, col in zip(LETTERS, ["choice_a", "choice_b", "choice_c", "choice_d"]):
        s = _clean_str(row.get(col))
        if s:
            raw_map[letter] = s

    gt_letter = _clean_str(row.get("answer_letter")).upper()
    gt_text = _clean_str(row.get("answer_text"))
    if not gt_text and gt_letter in raw_map:
        gt_text = raw_map[gt_letter]

    ordered_letters = [l for l in LETTERS if l in raw_map]
    choice_texts = [raw_map[l] for l in ordered_letters]
    gt_idx = ordered_letters.index(gt_letter) if gt_letter in ordered_letters else None
    if gt_idx is None and gt_text:
        for i, txt in enumerate(choice_texts):
            if txt.lower() == gt_text.lower():
                gt_idx = i
                break
    return choice_texts, gt_idx, gt_text


def _build_train_sample(
    rec: Dict[str, Any], rng: random.Random, open_ratio: float
) -> Dict[str, Any]:
    """Convert a train record to LLaVA-1.5 conversation (shuffled MCQ or short open-ended)."""
    question = rec["question"]
    choice_texts = list(rec["choice_texts"])
    gt_text = rec["gt_text"]

    # Only convert to open-ended if gt_text is non-empty and question does not reference choices
    can_open = bool(gt_text) and not bool(_OPTION_REF_RE.search(question))
    use_open = can_open and (rng.random() < open_ratio)
    if use_open:
        human_val = f"<image>\n{question}\n{OPEN_INSTRUCTION}"
        gpt_val = gt_text
        q_fmt = "open"
    else:
        indexed = list(enumerate(choice_texts))
        rng.shuffle(indexed)
        new_gt_letter = None
        labeled = []
        for pos, (orig_idx, txt) in enumerate(indexed):
            letter = LETTERS[pos]
            labeled.append((letter, txt))
            if orig_idx == rec["gt_idx"]:
                new_gt_letter = letter
        assert new_gt_letter is not None
        human_val = f"<image>\n{_format_mcq_prompt(question, labeled)}"
        gpt_val = new_gt_letter
        q_fmt = "mcq"

    return {
        "id": rec["id"],
        "image": rec["image"],
        "modality": rec["modality"],
        "mod_key": rec["mod_key"],
        "question_type": rec["question_type"],
        "format": q_fmt,
        "conversations": [
            {"from": "human", "value": human_val},
            {"from": "gpt", "value": gpt_val},
        ],
    }


def _build_eval_entry(rec: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    labeled = [(LETTERS[i], txt) for i, txt in enumerate(rec["choice_texts"])]
    gt_letter = LETTERS[rec["gt_idx"]]
    prompt_text = _format_mcq_prompt(rec["question"], labeled)
    q_item = {
        "question_id": rec["id"],
        "image": rec["image"],
        "text": prompt_text,
    }
    gt_item = {
        "question_id": rec["id"],
        "image": rec["image"],
        "text": prompt_text,
        "question": rec["question"],
        "answer_letter": gt_letter,
        "answer_text": rec["gt_text"],
        "choices": {letter: txt for letter, txt in labeled},
        "modality": rec["modality"],
        "mod_key": rec["mod_key"],
        "question_type": rec["question_type"],
    }
    return q_item, gt_item


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare OmniMedVQA-V2 for eval & Stage-2 mixing.")
    parser.add_argument("--repo-id", default="mtybilly/OmniMedVQA-V2", help="Hugging Face dataset repo ID.")
    parser.add_argument(
        "--output-root",
        default=os.path.join(
            os.environ.get("PERSONAL_ROOT", "/nobackup/proj/disk/naiss2026-4-1438/personal/lingkai"),
            "data",
            "omnimedvqa",
        ),
        help="Root directory for extracted images, eval JSONLs, and Stage-2 JSONs.",
    )
    parser.add_argument("--num-workers", type=int, default=16, help="Threads for parallel JPEG extraction.")
    parser.add_argument(
        "--max-per-modality",
        type=int,
        default=5000,
        help="Max training samples per modality in omnimedvqa_train_balanced.json (0 = no cap).",
    )
    parser.add_argument(
        "--open-ratio",
        type=float,
        default=0.30,
        help="Fraction of eligible Stage-2 OmniMedVQA items formatted as short open-ended (rest = shuffled MCQ).",
    )
    parser.add_argument(
        "--fast-eval-per-modality",
        type=int,
        default=250,
        help="Samples per modality in the stratified 2K fast-eval split.",
    )
    parser.add_argument(
        "--mix-llavamed-json",
        default=os.path.join(
            os.environ.get("PERSONAL_ROOT", "/nobackup/proj/disk/naiss2026-4-1438/personal/lingkai"),
            "data",
            "llava_med",
            "llava15",
            "llava_med_instruct_60kim_56210.json",
        ),
        help="Path to LLaVA-Med 60K-IM JSON to also emit a combined Stage-2 mix (pass '' to skip).",
    )
    parser.add_argument(
        "--llavamed-images-root",
        default=os.path.join(
            os.environ.get("PERSONAL_ROOT", "/nobackup/proj/disk/naiss2026-4-1438/personal/lingkai"),
            "data",
            "llava_med",
            "images",
        ),
        help="Root directory of LLaVA-Med images when building the combined Stage-2 mix.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    rng = random.Random(args.seed)
    out_root = Path(args.output_root).resolve()
    images_root = out_root / "images"
    eval_dir = out_root / "eval"
    llava_dir = out_root / "llava15"
    for d in (images_root, eval_dir, llava_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[omnimedvqa] Downloading mod-* parquet shards from {args.repo_id}...", flush=True)
    snap_dir = Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            allow_patterns=["mod-*/*.parquet"],
        )
    )
    parquet_files = sorted(snap_dir.glob("mod-*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No mod-*/*.parquet files found under {snap_dir}")
    print(f"[omnimedvqa] Found {len(parquet_files)} parquet shards across modality configs.", flush=True)

    raw_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "test": []}
    bad_rows = collections.Counter()
    # Global save status & pixel MD5 cache across all shards: rel_img -> (ok, pixel_md5)
    saved_info: Dict[str, Tuple[bool, Optional[str]]] = {}
    submitted: set = set()

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        for pq_path in parquet_files:
            mod_key = pq_path.parent.name
            if pq_path.name.startswith("train"):
                split = "train"
            elif pq_path.name.startswith("test"):
                split = "test"
            else:
                print(f"[omnimedvqa] Skipping unrecognized split shard: {pq_path.name}", flush=True)
                continue

            (images_root / mod_key).mkdir(parents=True, exist_ok=True)
            cols = [
                "image",
                "question",
                "choice_a",
                "choice_b",
                "choice_c",
                "choice_d",
                "answer_letter",
                "answer_text",
                "modality",
                "question_type",
            ]
            table = pq.read_table(pq_path, columns=cols)
            rows = table.to_pylist()

            futures = []
            pending = []
            for row_idx, row in enumerate(rows):
                img_obj = row.get("image")
                img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                if not img_bytes:
                    bad_rows["missing_image_bytes"] += 1
                    continue
                q_str = _clean_str(row.get("question"))
                choice_texts, gt_idx, gt_text = _extract_choices(row)
                if not q_str or len(choice_texts) < 2 or gt_idx is None:
                    bad_rows["malformed_qa"] += 1
                    continue

                byte_md5 = hashlib.md5(img_bytes).hexdigest()
                rel_img = f"{mod_key}/{byte_md5}.jpg"
                dst = images_root / rel_img
                if rel_img not in submitted:
                    submitted.add(rel_img)
                    fut = pool.submit(_save_rgb_jpeg, img_bytes, dst)
                else:
                    fut = None

                rec_id = f"{mod_key}_{split}_{pq_path.stem}_{row_idx:06d}"
                futures.append(fut)
                pending.append(
                    {
                        "id": rec_id,
                        "image": rel_img,
                        "byte_md5": byte_md5,
                        "mod_key": mod_key,
                        "modality": _clean_str(row.get("modality")) or mod_key,
                        "question_type": _clean_str(row.get("question_type")) or "Unknown",
                        "question": q_str,
                        "choice_texts": choice_texts,
                        "gt_idx": gt_idx,
                        "gt_text": gt_text,
                    }
                )

            for fut, rec in zip(futures, pending):
                if fut is not None:
                    saved_info[rec["image"]] = fut.result()

            for rec in pending:
                ok, pixel_md5 = saved_info.get(rec["image"], (False, None))
                if not ok or not pixel_md5:
                    bad_rows["corrupt_image"] += 1
                    continue
                rec["pixel_md5"] = pixel_md5
                raw_records[split].append(rec)

            print(
                f"[omnimedvqa] {mod_key}/{pq_path.name}: "
                f"train_total={len(raw_records['train'])}, test_total={len(raw_records['test'])}",
                flush=True,
            )

    # Strict zero-leakage check on BOTH raw-byte MD5 and decoded RGB pixel MD5
    test_byte_md5s = {r["byte_md5"] for r in raw_records["test"]}
    test_pixel_md5s = {r["pixel_md5"] for r in raw_records["test"]}
    clean_train = [
        r for r in raw_records["train"]
        if r["byte_md5"] not in test_byte_md5s and r["pixel_md5"] not in test_pixel_md5s
    ]
    dropped_overlap = len(raw_records["train"]) - len(clean_train)
    print(
        f"[omnimedvqa] Train/Test leakage check (byte+pixel MD5): dropped {dropped_overlap} overlapping train items "
        f"(clean_train={len(clean_train)}, test={len(raw_records['test'])})",
        flush=True,
    )

    # --- Option 1: Export Full Test & Stratified 2K Fast-Eval JSONLs ---
    test_by_mod: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in raw_records["test"]:
        test_by_mod[r["mod_key"]].append(r)

    with (eval_dir / "omnimedvqa_test_questions.jsonl").open("w", encoding="utf-8") as fq, (
        eval_dir / "omnimedvqa_test_gt.jsonl"
    ).open("w", encoding="utf-8") as fgt:
        for r in raw_records["test"]:
            q_item, gt_item = _build_eval_entry(r)
            fq.write(json.dumps(q_item, ensure_ascii=False) + "\n")
            fgt.write(json.dumps(gt_item, ensure_ascii=False) + "\n")

    fast_eval_records: List[Dict[str, Any]] = []
    for mod_key in sorted(test_by_mod.keys()):
        items = list(test_by_mod[mod_key])
        rng.shuffle(items)
        fast_eval_records.extend(items[: args.fast_eval_per_modality])
    with (eval_dir / "omnimedvqa_test_2k_questions.jsonl").open("w", encoding="utf-8") as fq, (
        eval_dir / "omnimedvqa_test_2k_gt.jsonl"
    ).open("w", encoding="utf-8") as fgt:
        for r in fast_eval_records:
            q_item, gt_item = _build_eval_entry(r)
            fq.write(json.dumps(q_item, ensure_ascii=False) + "\n")
            fgt.write(json.dumps(gt_item, ensure_ascii=False) + "\n")

    # --- Option 2: Build Full & Modality-Balanced Stage-2 Train JSONs ---
    train_by_mod: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in clean_train:
        train_by_mod[r["mod_key"]].append(r)

    balanced_raw: List[Dict[str, Any]] = []
    balanced_mod_counts: Dict[str, int] = {}
    for mod_key in sorted(train_by_mod.keys()):
        items = list(train_by_mod[mod_key])
        rng.shuffle(items)
        if args.max_per_modality > 0:
            items = items[: args.max_per_modality]
        balanced_raw.extend(items)
        balanced_mod_counts[mod_key] = len(items)
    rng.shuffle(balanced_raw)

    train_balanced = [_build_train_sample(r, rng, args.open_ratio) for r in balanced_raw]
    train_full = [_build_train_sample(r, rng, args.open_ratio) for r in clean_train]

    with (llava_dir / "omnimedvqa_train_balanced.json").open("w", encoding="utf-8") as f:
        json.dump(train_balanced, f, ensure_ascii=False)
    with (llava_dir / "omnimedvqa_train_full.json").open("w", encoding="utf-8") as f:
        json.dump(train_full, f, ensure_ascii=False)

    # Combined Stage-2 mix with derived relative paths under common image root
    mix_count = None
    mix_common_root = None
    if args.mix_llavamed_json and os.path.isfile(args.mix_llavamed_json):
        lm_img_root = Path(args.llavamed_images_root).resolve()
        mix_common_root = Path(os.path.commonpath([str(lm_img_root), str(images_root)]))
        lm_prefix = os.path.relpath(str(lm_img_root), str(mix_common_root))
        omni_prefix = os.path.relpath(str(images_root), str(mix_common_root))

        with open(args.mix_llavamed_json, "r", encoding="utf-8") as f:
            lm_data = json.load(f)
        mixed: List[Dict[str, Any]] = []
        for s in lm_data:
            item = dict(s)
            img_val = item.get("image")
            if img_val:
                item["image"] = os.path.join(lm_prefix, img_val)
            else:
                item.pop("image", None)
            mixed.append(item)
        for s in train_balanced:
            item = dict(s)
            item["image"] = os.path.join(omni_prefix, item["image"])
            mixed.append(item)
        rng.shuffle(mixed)
        with (llava_dir / "mix_llavamed60kim_omnimedvqa_train.json").open("w", encoding="utf-8") as f:
            json.dump(mixed, f, ensure_ascii=False)
        mix_count = len(mixed)

    fmt_counts = collections.Counter(x["format"] for x in train_balanced)
    summary = {
        "repo_id": args.repo_id,
        "images_root": str(images_root),
        "unique_images_saved": sum(1 for ok, _ in saved_info.values() if ok),
        "bad_rows": dict(bad_rows),
        "dropped_train_test_md5_overlap": dropped_overlap,
        "test_total": len(raw_records["test"]),
        "test_by_modality": {k: len(v) for k, v in sorted(test_by_mod.items())},
        "fast_eval_total": len(fast_eval_records),
        "train_clean_total": len(clean_train),
        "train_clean_by_modality": {k: len(v) for k, v in sorted(train_by_mod.items())},
        "train_balanced_total": len(train_balanced),
        "train_balanced_by_modality": balanced_mod_counts,
        "train_balanced_format_counts": dict(fmt_counts),
        "mix_llavamed60kim_omnimedvqa_total": mix_count,
        "mix_image_folder": str(mix_common_root) if mix_common_root else None,
    }
    with (llava_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[omnimedvqa] Done! Summary:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
