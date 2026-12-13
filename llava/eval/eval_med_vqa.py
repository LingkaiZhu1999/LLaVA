#!/usr/bin/env python3
"""
Standard LLaVA-Med Medical VQA evaluator (VQA-RAD, SLAKE, PathVQA, OmniMedVQA).

Metrics:
  - Closed-ended questions: normalized exact match accuracy (with leading yes/no extraction
    for generative responses, matching the LLaVA-Med evaluation protocol).
  - Open-ended questions: token recall (primary LLaVA-Med open-ended metric), token F1,
    and normalized exact match.

Usage:
  python -m llava.eval.eval_med_vqa \
      --gt /path/to/test_gt.jsonl \
      --pred /path/to/answers.jsonl \
      --output /path/to/metrics.json
"""

import argparse
import collections
import json
import re
import string
from pathlib import Path
from typing import Any, Dict, List, Tuple


_PUNCT_RE = re.compile(rf"[{re.escape(string.punctuation)}]+")
_ARTICLES = {"a", "an", "the"}


def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def normalize_text(text: str) -> str:
    text = _PUNCT_RE.sub(" ", str(text).lower()).strip()
    tokens = text.split()
    if len(tokens) > 1:
        tokens = [tok for tok in tokens if tok not in _ARTICLES]
    return " ".join(tokens)


def tokenize(text: str) -> List[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def infer_answer_type(gt_record: Dict[str, Any], gt_answer: str) -> str:
    raw = str(gt_record.get("answer_type", "")).strip().upper()
    if raw in ("CLOSED", "OPEN"):
        return raw
    if normalize_text(gt_answer) in ("yes", "no"):
        return "CLOSED"
    return "OPEN"


def score_closed(pred: str, gt: str) -> float:
    p_norm = normalize_text(pred)
    g_norm = normalize_text(gt)
    if not g_norm or not p_norm:
        return 0.0
    if p_norm == g_norm:
        return 1.0
    # For generative yes/no responses (e.g., "Yes, there is cardiomegaly.")
    if g_norm in ("yes", "no"):
        first_tok = p_norm.split()[0]
        if first_tok == g_norm:
            return 1.0
        # Fallback: word-boundary check only when the opposite polarity is absent
        has_yes = bool(re.search(r"\byes\b", p_norm))
        has_no = bool(re.search(r"\bno\b", p_norm))
        if g_norm == "yes" and has_yes and not has_no:
            return 1.0
        if g_norm == "no" and has_no and not has_yes:
            return 1.0
        return 0.0
    # Non-yes/no closed set: accept exact containment as standalone phrase
    if re.search(rf"\b{re.escape(g_norm)}\b", p_norm):
        return 1.0
    return 0.0


def score_open(pred: str, gt: str) -> Tuple[float, float, float]:
    """Return (token_recall, token_f1, exact_match)."""
    p_toks = tokenize(pred)
    g_toks = tokenize(gt)
    em = 1.0 if p_toks == g_toks else 0.0
    if not g_toks:
        return (1.0 if not p_toks else 0.0), em, em
    if not p_toks:
        return 0.0, 0.0, 0.0

    # Multiset overlap (Counter intersection) for precision/recall/F1
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, em
    recall = num_same / len(g_toks)
    precision = num_same / len(p_toks)
    f1 = 2.0 * precision * recall / (precision + recall)
    return recall, f1, em


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLaVA-Med predictions on medical VQA benchmarks.")
    parser.add_argument("--gt", required=True, help="Ground-truth JSON or JSONL file.")
    parser.add_argument("--pred", required=True, help="Model predictions JSONL file (from model_vqa / model_vqa_loader).")
    parser.add_argument("--output", default=None, help="Optional path to save detailed JSON metrics report.")
    args = parser.parse_args()

    gt_records = load_json_or_jsonl(args.gt)
    pred_records = load_json_or_jsonl(args.pred)

    pred_by_id: Dict[str, str] = {}
    for rec in pred_records:
        qid = str(rec.get("question_id", rec.get("qid", rec.get("id"))))
        pred_by_id[qid] = str(rec.get("text", rec.get("answer", rec.get("prediction", ""))))

    closed_scores: List[float] = []
    open_recalls: List[float] = []
    open_f1s: List[float] = []
    open_ems: List[float] = []
    missing_preds = 0
    per_item: List[Dict[str, Any]] = []

    for idx, rec in enumerate(gt_records):
        qid = str(rec.get("question_id", rec.get("qid", rec.get("id", idx))))
        gt_ans = str(rec.get("answer", rec.get("text", "")))
        q_type = infer_answer_type(rec, gt_ans)

        if qid not in pred_by_id:
            missing_preds += 1
            pred_ans = ""
        else:
            pred_ans = pred_by_id[qid]

        if q_type == "CLOSED":
            acc = score_closed(pred_ans, gt_ans)
            closed_scores.append(acc)
            per_item.append({
                "question_id": qid,
                "answer_type": "CLOSED",
                "gt": gt_ans,
                "pred": pred_ans,
                "accuracy": acc,
            })
        else:
            recall, f1, em = score_open(pred_ans, gt_ans)
            open_recalls.append(recall)
            open_f1s.append(f1)
            open_ems.append(em)
            per_item.append({
                "question_id": qid,
                "answer_type": "OPEN",
                "gt": gt_ans,
                "pred": pred_ans,
                "recall": recall,
                "f1": f1,
                "exact_match": em,
            })

    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0
    summary = {
        "total": len(gt_records),
        "missing_predictions": missing_preds,
        "closed_count": len(closed_scores),
        "closed_accuracy": mean(closed_scores),
        "open_count": len(open_recalls),
        "open_token_recall": mean(open_recalls),
        "open_token_f1": mean(open_f1s),
        "open_exact_match": mean(open_ems),
    }

    print("=== Medical VQA Evaluation ===")
    print(f"Total questions:      {summary['total']} (missing preds: {summary['missing_predictions']})")
    print(f"Closed ({summary['closed_count']:4d}):        Accuracy     = {summary['closed_accuracy'] * 100:.2f}%")
    print(f"Open   ({summary['open_count']:4d}):        Token Recall = {summary['open_token_recall'] * 100:.2f}%")
    print(f"                      Token F1     = {summary['open_token_f1'] * 100:.2f}%")
    print(f"                      Exact Match  = {summary['open_exact_match'] * 100:.2f}%")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "details": per_item}, f, indent=2, ensure_ascii=False)
        print(f"Saved detailed report -> {out_path}")


if __name__ == "__main__":
    main()
