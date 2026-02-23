"""Evaluation metrics for transcription and extraction."""

import logging
from typing import Any

import jiwer

logger = logging.getLogger(__name__)


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Word Error Rate between reference and hypothesis transcript.

    Args:
        reference: Ground truth text.
        hypothesis: Predicted/transcribed text.

    Returns:
        WER in [0, +inf), typically 0–1 (lower is better).
    """
    ref = (reference or "").strip()
    hyp = (hypothesis or "").strip()
    if not ref:
        return 0.0 if not hyp else float("inf")
    return jiwer.wer(ref, hyp)


def _normalize_action_item(item: dict[str, Any]) -> tuple[str, str, str]:
    """Normalize action item to (task, assigned_to, deadline) for comparison."""
    task = (item.get("task") or "").strip().lower()
    assigned = (item.get("assigned_to") or "").strip().lower()
    deadline = (item.get("deadline") or "").strip().lower()
    return (task, assigned, deadline)


def _action_items_set(payload: dict[str, Any]) -> set[tuple[str, str, str]]:
    """Extract set of normalized action items from extraction dict."""
    items = payload.get("action_items") or []
    out: set[tuple[str, str, str]] = set()
    for it in items:
        if isinstance(it, dict):
            out.add(_normalize_action_item(it))
        else:
            out.add(("", "", ""))
    return out


def evaluate_action_items(
    predicted: dict[str, Any],
    ground_truth: dict[str, Any],
) -> dict[str, float]:
    """
    Action item extraction metrics: precision, recall, F1.

    Compares predicted action items to ground truth (exact match on
    normalized task, assigned_to, deadline).

    Args:
        predicted: Extraction output from the model.
        ground_truth: Reference extraction with action_items.

    Returns:
        {"precision": float, "recall": float, "f1_score": float}
    """
    pred_set = _action_items_set(predicted)
    truth_set = _action_items_set(ground_truth)

    if not truth_set:
        precision = 1.0 if not pred_set else 0.0
        recall = 1.0
        f1 = 1.0 if not pred_set else 0.0
        return {"precision": precision, "recall": recall, "f1_score": f1}

    if not pred_set:
        return {"precision": 1.0, "recall": 0.0, "f1_score": 0.0}

    true_positives = len(pred_set & truth_set)
    precision = true_positives / len(pred_set)
    recall = true_positives / len(truth_set)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }
