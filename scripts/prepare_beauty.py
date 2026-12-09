"""Phase 1 Milestone 1: Prepare Amazon Beauty Leave-One-Out splits and Head/Tail item groups.

Usage:
    python scripts/prepare_beauty.py \
        --interactions data/raw/Beauty_5.json.gz \
        --metadata data/raw/meta_Beauty.json.gz \
        --output-dir data/processed/beauty
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gr_lab.amazon_beauty import (
    build_leave_one_out_splits,
    load_amazon_interactions,
    load_amazon_metadata,
    save_phase1_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Amazon Beauty Phase 1 splits.")
    parser.add_argument("--interactions", type=Path, required=True, help="Path to Beauty interactions (.json/.jsonl/.json.gz)")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional path to Beauty metadata (.json/.jsonl/.json.gz)")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/beauty"))
    parser.add_argument("--min-user", type=int, default=5)
    parser.add_argument("--min-item", type=int, default=5)
    parser.add_argument("--head-ratio", type=float, default=0.2)
    args = parser.parse_args()

    interactions = load_amazon_interactions(args.interactions)
    metadata = load_amazon_metadata(args.metadata) if args.metadata else {}

    splits = build_leave_one_out_splits(
        interactions=interactions,
        metadata=metadata,
        min_user_interactions=args.min_user,
        min_item_interactions=args.min_item,
        head_ratio=args.head_ratio,
    )
    paths = save_phase1_splits(splits, args.output_dir)

    print("=== Amazon Beauty Phase 1 切分完成 ===")
    print(json.dumps(splits["stats"], ensure_ascii=False, indent=2))
    for name, p in paths.items():
        print(f"  - {name}: {p}")


if __name__ == "__main__":
    main()
