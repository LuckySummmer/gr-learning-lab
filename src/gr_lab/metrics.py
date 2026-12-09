"""Authoritative ranking metrics (Recall@K, NDCG@K) with Overall / Head / Tail breakdown."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence


def compute_ranking_metrics(
    predictions: Sequence[Sequence[int]],
    targets: Sequence[int],
    item_to_group: dict[str, str] | dict[int, str],
    ks: Sequence[int] = (5, 10),
) -> dict[str, dict[str, float]]:
    """Compute Recall@K and NDCG@K across overall, head, and tail target items."""
    if len(predictions) != len(targets):
        raise ValueError(f"预测条数 ({len(predictions)}) 与目标条数 ({len(targets)}) 不一致")

    buckets: dict[str, dict[str, list[float]]] = {
        group: {f"{m}@{k}": [] for k in ks for m in ("Recall", "NDCG")}
        for group in ("overall", "head", "tail")
    }

    for preds, target in zip(predictions, targets):
        group = item_to_group.get(str(target), item_to_group.get(target, "tail"))
        if group not in ("head", "tail"):
            group = "tail"

        for k in ks:
            top_k = list(preds[:k])
            if target in top_k:
                rank = top_k.index(target) + 1
                recall = 1.0
                ndcg = 1.0 / math.log2(rank + 1)
            else:
                recall = 0.0
                ndcg = 0.0

            for bucket_name in ("overall", group):
                buckets[bucket_name][f"Recall@{k}"].append(recall)
                buckets[bucket_name][f"NDCG@{k}"].append(ndcg)

    summary: dict[str, dict[str, float]] = {}
    for bucket_name, metric_lists in buckets.items():
        summary[bucket_name] = {
            metric_name: (round(sum(vals) / len(vals), 6) if vals else 0.0)
            for metric_name, vals in metric_lists.items()
        }
        summary[bucket_name]["count"] = len(next(iter(metric_lists.values()))) if metric_lists else 0
    return summary


def evaluate_predictions_file(
    pred_path: str | Path,
    test_path: str | Path,
    item_group_path: str | Path,
    ks: Sequence[int] = (5, 10),
) -> dict[str, dict[str, float]]:
    """Evaluate a predictions JSONL ({user_id, preds: [...]}) against authoritative test.jsonl."""
    test_rows = [json.loads(line) for line in Path(test_path).open("r", encoding="utf-8") if line.strip()]
    pred_rows = [json.loads(line) for line in Path(pred_path).open("r", encoding="utf-8") if line.strip()]
    pred_by_user = {row["user_id"]: row["preds"] for row in pred_rows}

    predictions = [pred_by_user.get(row["user_id"], []) for row in test_rows]
    targets = [int(row["target"]) for row in test_rows]
    item_group = json.loads(Path(item_group_path).read_text(encoding="utf-8"))
    return compute_ranking_metrics(predictions, targets, item_group["item_to_group"], ks=ks)
