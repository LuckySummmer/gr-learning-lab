"""Amazon Beauty dataset loader, Leave-One-Out splitter, and Head/Tail grouper.

Produces the single authoritative Phase 1 data artifacts:
  - train.jsonl
  - valid.jsonl
  - test.jsonl
  - item_group.json
  - item_meta.jsonl
"""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _open_maybe_gzip(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _parse_json_lines(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with _open_maybe_gzip(path) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name} 第 {line_num} 行 JSON 解析失败: {exc}") from exc
    return records


def load_amazon_interactions(path: str | Path) -> list[dict[str, Any]]:
    """Load Amazon Beauty interactions (supports 2014/2018/2023 JSONL or .json.gz)."""
    raw_records = _parse_json_lines(Path(path))
    interactions: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_records, start=1):
        user_id = rec.get("reviewerID") or rec.get("user_id")
        item_id = rec.get("parent_asin") or rec.get("asin") or rec.get("item_id")
        rating = rec.get("overall") if rec.get("overall") is not None else rec.get("rating")
        ts = rec.get("unixReviewTime") if rec.get("unixReviewTime") is not None else rec.get("timestamp")
        if user_id is None or item_id is None or ts is None:
            raise ValueError(f"第 {idx} 条交互缺少必要字段 (user/item/timestamp): {rec}")
        interactions.append(
            {
                "raw_user_id": str(user_id),
                "raw_item_id": str(item_id),
                "rating": float(rating) if rating is not None else 0.0,
                "timestamp": int(ts),
            }
        )
    return interactions


def load_amazon_metadata(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load Amazon Beauty item metadata keyed by raw item ID (asin / parent_asin)."""
    raw_records = _parse_json_lines(Path(path))
    meta_by_id: dict[str, dict[str, Any]] = {}
    for rec in raw_records:
        item_id = rec.get("parent_asin") or rec.get("asin") or rec.get("item_id")
        if not item_id:
            continue
        item_id = str(item_id)
        categories = rec.get("categories") or rec.get("category") or []
        if categories and isinstance(categories[0], list):
            flat_cats = [str(c) for sub in categories for c in sub]
        elif isinstance(categories, list):
            flat_cats = [str(c) for c in categories]
        else:
            flat_cats = [str(categories)]

        description = rec.get("description") or ""
        if isinstance(description, list):
            description = " ".join(str(x) for x in description)

        meta_by_id[item_id] = {
            "raw_item_id": item_id,
            "title": str(rec.get("title") or "").strip(),
            "brand": str(rec.get("brand") or rec.get("store") or "").strip(),
            "categories": flat_cats,
            "price": str(rec.get("price") or "").strip(),
            "description": str(description).strip(),
        }
    return meta_by_id


def filter_k_core(
    interactions: list[dict[str, Any]],
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
) -> list[dict[str, Any]]:
    """Iteratively filter users and items with fewer than k interactions."""
    current = list(interactions)
    while True:
        user_counts = Counter(x["raw_user_id"] for x in current)
        item_counts = Counter(x["raw_item_id"] for x in current)
        filtered = [
            x
            for x in current
            if user_counts[x["raw_user_id"]] >= min_user_interactions
            and item_counts[x["raw_item_id"]] >= min_item_interactions
        ]
        if len(filtered) == len(current):
            return filtered
        current = filtered


def build_leave_one_out_splits(
    interactions: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]] | None = None,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
    head_ratio: float = 0.2,
) -> dict[str, Any]:
    """Run k-core filtering, Leave-One-Out splitting, and train-only Head/Tail grouping."""
    if not (0.0 < head_ratio < 1.0):
        raise ValueError(f"head_ratio 必须在 (0, 1) 之间，实际为 {head_ratio}")

    filtered = filter_k_core(
        interactions,
        min_user_interactions=max(3, min_user_interactions),
        min_item_interactions=min_item_interactions,
    )

    # Deduplicate (user, item) keeping earliest interaction, then sort per user by (timestamp, raw_item_id)
    user_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        user_events[row["raw_user_id"]].append(row)

    cleaned_user_seqs: dict[str, list[dict[str, Any]]] = {}
    for user_id in sorted(user_events.keys()):
        events = sorted(user_events[user_id], key=lambda e: (e["timestamp"], e["raw_item_id"]))
        seen_items: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for ev in events:
            if ev["raw_item_id"] in seen_items:
                continue
            seen_items.add(ev["raw_item_id"])
            deduped.append(ev)
        if len(deduped) >= 3:
            cleaned_user_seqs[user_id] = deduped

    # Deterministic contiguous indexing: users 0..U-1, items 0..I-1
    all_raw_items = sorted(
        {ev["raw_item_id"] for seq in cleaned_user_seqs.values() for ev in seq}
    )
    raw_to_item_idx = {raw_id: idx for idx, raw_id in enumerate(all_raw_items)}
    all_raw_users = sorted(cleaned_user_seqs.keys())
    raw_to_user_idx = {raw_id: idx for idx, raw_id in enumerate(all_raw_users)}

    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    train_item_freq: Counter[int] = Counter()

    for raw_user_id in all_raw_users:
        uid = raw_to_user_idx[raw_user_id]
        seq = cleaned_user_seqs[raw_user_id]
        item_ids = [raw_to_item_idx[ev["raw_item_id"]] for ev in seq]
        ratings = [ev["rating"] for ev in seq]
        timestamps = [ev["timestamp"] for ev in seq]

        train_items = item_ids[:-2]
        train_ratings = ratings[:-2]
        train_timestamps = timestamps[:-2]
        train_item_freq.update(train_items)

        train_rows.append(
            {
                "user_id": uid,
                "raw_user_id": raw_user_id,
                "item_ids": train_items,
                "ratings": train_ratings,
                "timestamps": train_timestamps,
            }
        )
        valid_rows.append(
            {
                "user_id": uid,
                "raw_user_id": raw_user_id,
                "history": train_items,
                "history_ratings": train_ratings,
                "target": item_ids[-2],
                "target_rating": ratings[-2],
                "target_timestamp": timestamps[-2],
            }
        )
        test_rows.append(
            {
                "user_id": uid,
                "raw_user_id": raw_user_id,
                "history": item_ids[:-1],
                "history_ratings": ratings[:-1],
                "target": item_ids[-1],
                "target_rating": ratings[-1],
                "target_timestamp": timestamps[-1],
            }
        )

    # Head (top 20% by train frequency) vs Tail (bottom 80%), computed strictly on train split
    num_items = len(all_raw_items)
    ranked_items = sorted(
        range(num_items),
        key=lambda iid: (-train_item_freq.get(iid, 0), iid),
    )
    head_cutoff = max(1, int(round(num_items * head_ratio)))
    head_set = set(ranked_items[:head_cutoff])

    item_group = {
        "head_ratio": head_ratio,
        "num_items": num_items,
        "num_head": len(head_set),
        "num_tail": num_items - len(head_set),
        "item_to_group": {
            str(iid): ("head" if iid in head_set else "tail") for iid in range(num_items)
        },
        "train_item_freq": {str(iid): int(train_item_freq.get(iid, 0)) for iid in range(num_items)},
    }

    metadata = metadata or {}
    item_meta_rows: list[dict[str, Any]] = []
    for iid, raw_item_id in enumerate(all_raw_items):
        meta = metadata.get(raw_item_id, {})
        title = meta.get("title", "")
        brand = meta.get("brand", "")
        categories = meta.get("categories", [])
        description = meta.get("description", "")
        text_parts = [
            f"Title: {title}" if title else f"Item: {raw_item_id}",
            f"Brand: {brand}" if brand else "",
            f"Categories: {', '.join(categories)}" if categories else "",
            f"Description: {description[:300]}" if description else "",
        ]
        item_meta_rows.append(
            {
                "item_id": iid,
                "raw_item_id": raw_item_id,
                "title": title,
                "brand": brand,
                "categories": categories,
                "price": meta.get("price", ""),
                "description": description,
                "text": " | ".join(p for p in text_parts if p),
                "group": item_group["item_to_group"][str(iid)],
            }
        )

    return {
        "train": train_rows,
        "valid": valid_rows,
        "test": test_rows,
        "item_group": item_group,
        "item_meta": item_meta_rows,
        "stats": {
            "num_users": len(all_raw_users),
            "num_items": num_items,
            "num_train_interactions": sum(len(r["item_ids"]) for r in train_rows),
            "num_valid": len(valid_rows),
            "num_test": len(test_rows),
            "num_head_items": len(head_set),
            "num_tail_items": num_items - len(head_set),
        },
    }


def save_phase1_splits(splits: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Persist train/valid/test.jsonl, item_meta.jsonl, and item_group.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for name in ("train", "valid", "test", "item_meta"):
        p = out / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for row in splits[name]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[name] = p

    group_path = out / "item_group.json"
    group_path.write_text(
        json.dumps(splits["item_group"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["item_group"] = group_path
    return paths
