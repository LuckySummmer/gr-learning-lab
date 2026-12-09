"""Codebook quality evaluator and Semantic ID formatter for Phase 1 comparison."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np


def evaluate_codebook(
    X: np.ndarray,
    reconstructed: np.ndarray,
    codes_3layer: np.ndarray,
    codebook_size: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Compute the 4 Phase 1 codebook metrics: utilization, collision rate, MSE, elapsed time."""
    X = np.asarray(X, dtype=np.float32)
    reconstructed = np.asarray(reconstructed, dtype=np.float32)
    codes_3layer = np.asarray(codes_3layer, dtype=np.int64)
    n_items, n_layers = codes_3layer.shape

    per_layer_util = [
        len(set(codes_3layer[:, layer].tolist())) / float(codebook_size)
        for layer in range(n_layers)
    ]
    mean_utilization = float(np.mean(per_layer_util))

    tuples = [tuple(int(v) for v in row) for row in codes_3layer]
    counts = Counter(tuples)
    unique_prefixes = len(counts)
    # Collision rate = fraction of items that share a 3-layer code with at least one other item
    collided_items = sum(c for c in counts.values() if c > 1)
    collision_rate = collided_items / float(n_items) if n_items > 0 else 0.0
    duplicate_rate = (n_items - unique_prefixes) / float(n_items) if n_items > 0 else 0.0
    max_bucket_size = max(counts.values()) if counts else 0

    mse = float(np.square(X - reconstructed).mean())

    return {
        "num_items": n_items,
        "codebook_size": codebook_size,
        "per_layer_utilization": [round(u, 4) for u in per_layer_util],
        "mean_utilization": round(mean_utilization, 4),
        "unique_3layer_codes": unique_prefixes,
        "collision_rate": round(collision_rate, 4),
        "duplicate_rate": round(duplicate_rate, 4),
        "max_collision_bucket": int(max_bucket_size),
        "reconstruction_mse": round(mse, 6),
        "elapsed_seconds": round(float(elapsed_seconds), 3),
    }


def format_semantic_id(code_row: list[int] | np.ndarray) -> list[str]:
    """Convert numeric code [c0, c1, c2, c3] to token list ['<a_c0>', '<b_c1>', '<c_c2>', '<d_c3>']."""
    prefixes = ["a", "b", "c", "d", "e", "f"]
    return [f"<{prefixes[i]}_{int(v)}>" for i, v in enumerate(code_row)]


def save_semantic_ids(codes_4layer: np.ndarray, path: str | Path) -> Path:
    """Save item_id -> numeric codes & token strings as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        str(item_id): {
            "codes": [int(v) for v in row],
            "tokens": format_semantic_id(row),
        }
        for item_id, row in enumerate(codes_4layer)
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def render_codebook_comparison_markdown(results: dict[str, dict[str, Any]]) -> str:
    """Render Phase 1 4-metric codebook comparison table in Markdown."""
    lines = [
        "| 方案 | 码本平均利用率 | 3层碰撞率 | 最大冲突桶 | 重构 MSE | 耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in results.items():
        lines.append(
            f"| **{name}** | {m['mean_utilization']*100:.2f}% | "
            f"{m['collision_rate']*100:.2f}% | {m['max_collision_bucket']} | "
            f"{m['reconstruction_mse']:.6f} | {m['elapsed_seconds']:.2f} |"
        )
    return "\n".join(lines)
