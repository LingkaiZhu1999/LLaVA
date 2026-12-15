#!/usr/bin/env python3
"""
OmniMedVQA Multiple-Choice Evaluator (per-modality & per-question-type breakdown).

Supports:
  - Direct option-letter extraction: "A", "A.", "(A)", "Option A", "Choice B",
    "The correct answer is B.", "<answer> C </answer>"
  - Guards against lowercase article "a" ("The answer is a benign nevus") and hyphenated
    medical terms ("B-mode ultrasound", "B-cell lymphoma", "C-spine", "D-dimer").
  - Text-fallback matching: if no unambiguous option letter is found, matches normalized
    choice text uniquely against the options (reports both strict letter accuracy and overall accuracy).

Usage:
  python -m llava.eval.eval_omnimedvqa \
      --gt /path/to/omnimedvqa_test_gt.jsonl \
      --pred /path/to/preds.jsonl \
      --output /path/to/metrics.json
"""

import argparse
import collections
import json
import re
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_PUNCT_RE = re.compile(rf"[{re.escape(string.punctuation)}]+")
_LETTERS = ("A", "B", "C", "D")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_text(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", str(text).lower()).split())


def extract_choice(pred: str, choices: Dict[str, str]) -> Tuple[Optional[str], str]:
    """Return (predicted_letter_or_None, match_method: 'letter'|'text'|'none')."""
    raw = str(pred).strip()
    if not raw:
        return None, "none"

    valid_letters = [l for l in _LETTERS if l in choices]
    if not valid_letters:
        return None, "none"
    upper_group = "".join(valid_letters)
    lower_group = upper_group.lower()

    # 1. Explicit <answer> X </answer> tag
    m = re.search(rf"<answer>\s*\(?([{upper_group}])\)?\s*</answer>", raw, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper(), "letter"

    # 2. Explicit keyword phrase:
    #    - "Option A", "Choice B.", "The correct answer is Option C", "Answer: D"
    #    - Case-sensitive for bare uppercase [A-D] followed by words (never matches article "a"),
    #      and never matches hyphenated medical terms like "B-cell" or "B-mode".
    kw_prefix = r"(?:(?i:the\s+)?(?i:correct\s+)?(?i:answer|option|choice)\s*(?:(?i:is|:)\s*(?:(?i:option|choice)\s+)?|(?i:option|choice)?\s+))"
    # Strictly require either "option/choice <letter>" or "answer is/: <letter>"
    kw_strict = (
        r"(?:(?i:the\s+)?(?i:correct\s+)?"
        r"(?:(?i:answer)\s*(?:(?i:is)|:)\s*(?:(?i:option|choice)\s+)?|"
        r"(?i:option|choice)\s*(?:(?i:is|:)\s*)?))"
    )
    # 2a. Uppercase option letter (not immediately followed by hyphen+letter like "B-cell")
    m = re.search(
        rf"(?:^|\b){kw_strict}\(?([{upper_group}])\)?(?!-[A-Za-z])(?:\b|[.\)\s,:;]|$)",
        raw,
    )
    if m:
        return m.group(1).upper(), "letter"

    # 2b. Lowercase option letter only when explicitly parenthesized or ending/punctuated
    m = re.search(
        rf"(?:^|\b){kw_strict}(?:\(([{lower_group}])\)|([{lower_group}])(?:\s*$|[\.\),;:](?:\s|$)))",
        raw,
    )
    if m:
        letter = m.group(1) or m.group(2)
        return letter.upper(), "letter"

    # 3. Leading option letter at start of response:
    #    "A", "a", "B.", "(C) X-ray", "D: Ultrasound", "A) CT"
    #    Excludes "A chest X-ray..." and hyphenated terms "B-mode ultrasound", "C-spine"
    m = re.match(
        rf"^\s*(?:\(([{upper_group}{lower_group}])\)|([{upper_group}{lower_group}])(?:\s*$|[\.\):](?:\s|$)|\s+-\s+))",
        raw,
    )
    if m:
        letter = m.group(1) or m.group(2)
        return letter.upper(), "letter"

    # 4. Fallback: unique normalized choice-text match
    p_norm = normalize_text(raw)
    if p_norm:
        exact_hits = [l for l in valid_letters if normalize_text(choices[l]) == p_norm]
        if len(exact_hits) == 1:
            return exact_hits[0], "text"
        sub_hits = []
        for l in valid_letters:
            c_norm = normalize_text(choices[l])
            if c_norm and re.search(rf"\b{re.escape(c_norm)}\b", p_norm):
                sub_hits.append(l)
        if len(sub_hits) == 1:
            return sub_hits[0], "text"

    return None, "none"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions on OmniMedVQA MCQ benchmark.")
    parser.add_argument("--gt", required=True, help="Ground-truth JSONL from prepare_omnimedvqa.py.")
    parser.add_argument("--pred", required=True, help="Predictions JSONL from model_vqa_loader.")
    parser.add_argument("--output", default=None, help="Optional path to save detailed JSON report.")
    args = parser.parse_args()

    gt_records = load_jsonl(args.gt)
    pred_records = load_jsonl(args.pred)
    pred_by_id = {str(r["question_id"]): str(r.get("text", "")) for r in pred_records}

    by_mod: Dict[str, List[float]] = collections.defaultdict(list)
    by_qtype: Dict[str, List[float]] = collections.defaultdict(list)
    all_scores: List[float] = []
    letter_scores: List[float] = []
    method_counts = collections.Counter()
    missing = 0
    details: List[Dict[str, Any]] = []

    for rec in gt_records:
        qid = str(rec["question_id"])
        gt_letter = str(rec["answer_letter"]).strip().upper()
        choices = rec.get("choices", {})
        mod = str(rec.get("modality", rec.get("mod_key", "Unknown")))
        qtype = str(rec.get("question_type", "Unknown"))

        if qid not in pred_by_id:
            missing += 1
            pred_raw = ""
        else:
            pred_raw = pred_by_id[qid]

        pred_letter, method = extract_choice(pred_raw, choices)
        method_counts[method] += 1
        correct = 1.0 if pred_letter == gt_letter else 0.0
        letter_correct = 1.0 if (method == "letter" and pred_letter == gt_letter) else 0.0

        all_scores.append(correct)
        letter_scores.append(letter_correct)
        by_mod[mod].append(correct)
        by_qtype[qtype].append(correct)
        details.append(
            {
                "question_id": qid,
                "modality": mod,
                "question_type": qtype,
                "gt_letter": gt_letter,
                "pred_letter": pred_letter,
                "method": method,
                "correct": correct,
                "pred_raw": pred_raw,
            }
        )

    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0
    mod_accs = {k: mean(v) for k, v in sorted(by_mod.items())}
    qtype_accs = {k: mean(v) for k, v in sorted(by_qtype.items())}

    summary = {
        "total": len(gt_records),
        "missing_predictions": missing,
        "micro_accuracy": mean(all_scores),
        "macro_modality_accuracy": mean(list(mod_accs.values())),
        "strict_letter_accuracy": mean(letter_scores),
        "match_methods": dict(method_counts),
        "by_modality": {k: {"count": len(by_mod[k]), "accuracy": mod_accs[k]} for k in sorted(by_mod)},
        "by_question_type": {k: {"count": len(by_qtype[k]), "accuracy": qtype_accs[k]} for k in sorted(by_qtype)},
    }

    print("=== OmniMedVQA Evaluation ===")
    print(f"Total: {summary['total']} (missing: {missing}) | Match methods: {summary['match_methods']}")
    print(f"Micro Accuracy:          {summary['micro_accuracy'] * 100:.2f}%")
    print(f"Macro Modality Accuracy: {summary['macro_modality_accuracy'] * 100:.2f}%")
    print(f"Strict Letter Accuracy:  {summary['strict_letter_accuracy'] * 100:.2f}%")
    print("\nPer-Modality Accuracy:")
    for k in sorted(by_mod):
        print(f"  {k:<32} ({len(by_mod[k]):5d}): {mod_accs[k] * 100:6.2f}%")
    print("\nPer-Question-Type Accuracy:")
    for k in sorted(by_qtype):
        print(f"  {k:<32} ({len(by_qtype[k]):5d}): {qtype_accs[k] * 100:6.2f}%")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "details": details}, f, indent=2, ensure_ascii=False)
        print(f"\nSaved detailed report -> {out_path}")


if __name__ == "__main__":
    main()
