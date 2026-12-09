"""Phase 2-W1: Multi-task SFT prompt construction for Qwen2.5 Generative Recommendation.

Implements RedGR Innovation 2 (Multi-task Prompting):
  - Task 1 (`next_item`): Predict the next interacted item Semantic ID.
  - Task 2 (`high_rating_item`): Predict the next high-satisfaction (rating >= 4.0) item Semantic ID.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


NEXT_ITEM_TEMPLATE = (
    "Task: Predict the next Beauty product Semantic ID the user will interact with.\n"
    "User History: {history}\n"
    "Next Product: "
)

HIGH_RATING_TEMPLATE = (
    "Task: Predict the next Beauty product Semantic ID the user will rate highly (4-5 stars).\n"
    "User History: {history}\n"
    "High-Rated Product: "
)


def load_semantic_id_map(sid_path: str | Path) -> tuple[dict[int, str], dict[str, int], list[str]]:
    """Load sid_rqkmeans_fused.json -> (item_to_sid_str, sid_str_to_item, sorted_unique_tokens)."""
    raw = json.loads(Path(sid_path).read_text(encoding="utf-8"))
    item_to_sid: dict[int, str] = {}
    sid_to_item: dict[str, int] = {}
    unique_tokens: set[str] = set()

    for k, v in raw.items():
        iid = int(k)
        tokens = list(v["tokens"])
        sid_str = "".join(tokens)
        item_to_sid[iid] = sid_str
        sid_to_item[sid_str] = iid
        unique_tokens.update(tokens)

    return item_to_sid, sid_to_item, sorted(unique_tokens)


def format_history_sids(item_ids: list[int], item_to_sid: dict[int, str], max_history: int = 20) -> str:
    """Format the most recent `max_history` items as space-separated 4-token Semantic IDs."""
    recent = item_ids[-max_history:]
    return " ".join(item_to_sid[iid] for iid in recent)


def build_multitask_sft_samples(
    train_rows: list[dict[str, Any]],
    item_to_sid: dict[int, str],
    max_history: int = 20,
    include_high_rating_task: bool = True,
    high_rating_threshold: float = 4.0,
) -> list[dict[str, Any]]:
    """Expand train.jsonl via sliding windows into multi-task (prompt, completion) SFT records."""
    samples: list[dict[str, Any]] = []

    for row in train_rows:
        uid = int(row["user_id"])
        seq = row["item_ids"]
        ratings = row.get("ratings") or [0.0] * len(seq)

        for end in range(1, len(seq)):
            hist_ids = seq[max(0, end - max_history) : end]
            target_id = int(seq[end])
            target_rating = float(ratings[end])

            hist_str = format_history_sids(hist_ids, item_to_sid, max_history=max_history)
            target_sid = item_to_sid[target_id]

            # Task 1: General next-item interaction prediction
            samples.append(
                {
                    "user_id": uid,
                    "task": "next_item",
                    "target_item_id": target_id,
                    "target_rating": target_rating,
                    "prompt": NEXT_ITEM_TEMPLATE.format(history=hist_str),
                    "completion": target_sid,
                }
            )

            # Task 2: High-satisfaction (4-5 star) item prediction
            if include_high_rating_task and target_rating >= high_rating_threshold:
                samples.append(
                    {
                        "user_id": uid,
                        "task": "high_rating_item",
                        "target_item_id": target_id,
                        "target_rating": target_rating,
                        "prompt": HIGH_RATING_TEMPLATE.format(history=hist_str),
                        "completion": target_sid,
                    }
                )

    return samples


def build_eval_prompt(history_ids: list[int], item_to_sid: dict[int, str], max_history: int = 20) -> str:
    """Build standard next-item evaluation prompt for test.jsonl."""
    hist_str = format_history_sids(history_ids, item_to_sid, max_history=max_history)
    return NEXT_ITEM_TEMPLATE.format(history=hist_str)
