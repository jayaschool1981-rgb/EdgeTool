"""Dataset loading and formatting utilities for EdgeTool-1.5B function-calling fine-tuning."""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = (
    "You are EdgeTool, a precise on-device function-calling assistant. "
    "Given a user request and a JSON list of available tools, respond ONLY with "
    "a valid JSON array of tool calls, each containing \"name\" and \"arguments\". "
    "Do not include any extra explanation or markdown formatting."
)


def _ensure_json_str(value: Any) -> str:
    """Normalize a JSON string or Python object into a compact JSON string."""
    if isinstance(value, str):
        parsed = json.loads(value)
        return json.dumps(parsed, ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False)


def build_user_prompt(query: str, tools: Any) -> str:
    """Build the user message containing available tool schemas and the user query."""
    tools_str = _ensure_json_str(tools)
    return f"Available tools:\n{tools_str}\n\nUser request:\n{query.strip()}"


def format_example_messages(example: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw xlam-function-calling row into ChatML-style messages."""
    user_prompt = build_user_prompt(example["query"], example["tools"])
    target_json = _ensure_json_str(example["answers"])
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_json},
        ],
        "query": example["query"],
        "tools": _ensure_json_str(example["tools"]),
        "answers": target_json,
    }


def is_valid_row(example: dict[str, Any]) -> bool:
    """Return True if the row has non-empty query, valid JSON tools list, and valid JSON answers list."""
    try:
        if not example.get("query") or not str(example["query"]).strip():
            return False
        tools = json.loads(example["tools"]) if isinstance(example["tools"], str) else example["tools"]
        answers = json.loads(example["answers"]) if isinstance(example["answers"], str) else example["answers"]
        return isinstance(tools, list) and len(tools) > 0 and isinstance(answers, list) and len(answers) > 0
    except Exception:
        return False


def load_and_split_dataset(
    dataset_name: str = "argilla/apigen-function-calling",
    train_size: int = 2500,
    eval_size: int = 200,
    seed: int = 42,
):
    """Load, shuffle, and split the function-calling dataset into train and eval sets."""
    from datasets import load_dataset

    raw_ds = load_dataset(dataset_name, split="train")
    shuffled = raw_ds.shuffle(seed=seed)

    candidate_count = min(len(shuffled), (train_size + eval_size) * 2)
    filtered = shuffled.select(range(candidate_count)).filter(is_valid_row)
    total_needed = min(len(filtered), train_size + eval_size)
    subset = filtered.select(range(total_needed))
    formatted = subset.map(format_example_messages, remove_columns=subset.column_names)

    actual_eval = min(eval_size, len(formatted) // 5 if len(formatted) < train_size + eval_size else eval_size)
    actual_train = len(formatted) - actual_eval

    train_ds = formatted.select(range(actual_train))
    eval_ds = formatted.select(range(actual_train, actual_train + actual_eval))
    return train_ds, eval_ds
