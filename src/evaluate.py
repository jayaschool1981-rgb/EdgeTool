"""Evaluation utilities for comparing Base vs. Fine-Tuned function-calling models."""

from __future__ import annotations

import json
import re
from typing import Any


def strip_code_fences(text: str) -> str:
    """Remove optional markdown code fences around JSON output."""
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def parse_tool_calls(text: str) -> tuple[bool, bool, list[dict[str, Any]] | None]:
    """Parse model output into a list of tool-call dicts.

    Returns:
        (is_strict_json, is_parsed_json, parsed_calls_or_none)
    """
    stripped = text.strip()
    strict_ok = False
    parsed_obj: Any = None

    try:
        parsed_obj = json.loads(stripped)
        strict_ok = True
    except json.JSONDecodeError:
        cleaned = strip_code_fences(stripped)
        try:
            parsed_obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return False, False, None

    if isinstance(parsed_obj, dict) and "name" in parsed_obj:
        parsed_obj = [parsed_obj]

    if not isinstance(parsed_obj, list):
        return strict_ok, False, None

    normalized: list[dict[str, Any]] = []
    for item in parsed_obj:
        if not isinstance(item, dict) or "name" not in item:
            return strict_ok, False, None
        args = item.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        normalized.append({"name": item["name"], "arguments": args})

    return strict_ok, True, normalized


def score_prediction(prediction_text: str, ground_truth_json: str) -> dict[str, bool]:
    """Score a single prediction against ground-truth tool calls."""
    gt_calls = json.loads(ground_truth_json)
    strict_ok, parsed_ok, pred_calls = parse_tool_calls(prediction_text)

    if not parsed_ok or pred_calls is None:
        return {
            "strict_json": strict_ok,
            "valid_json": False,
            "tool_name_match": False,
            "exact_match": False,
        }

    pred_names = [c["name"] for c in pred_calls]
    gt_names = [c["name"] for c in gt_calls]
    name_match = pred_names == gt_names
    exact_match = pred_calls == gt_calls

    return {
        "strict_json": strict_ok,
        "valid_json": True,
        "tool_name_match": name_match,
        "exact_match": exact_match,
    }


def evaluate_predictions(predictions: list[str], ground_truths: list[str]) -> dict[str, float]:
    """Compute aggregate accuracy metrics across all evaluation examples."""
    if not predictions:
        return {
            "strict_json_pct": 0.0,
            "valid_json_pct": 0.0,
            "tool_name_accuracy_pct": 0.0,
            "exact_match_pct": 0.0,
        }

    totals = {"strict_json": 0, "valid_json": 0, "tool_name_match": 0, "exact_match": 0}
    for pred, gt in zip(predictions, ground_truths):
        res = score_prediction(pred, gt)
        for key in totals:
            totals[key] += int(res[key])

    n = len(predictions)
    return {
        "strict_json_pct": round(100.0 * totals["strict_json"] / n, 2),
        "valid_json_pct": round(100.0 * totals["valid_json"] / n, 2),
        "tool_name_accuracy_pct": round(100.0 * totals["tool_name_match"] / n, 2),
        "exact_match_pct": round(100.0 * totals["exact_match"] / n, 2),
    }
