"""Phase 1 Milestone 2: BGE-small encoding + RQ-Kmeans vs RQ-VAE (+ Text/Collab fusion) comparison.

Usage:
    python scripts/run_codebook_exp.py \
        --data-dir data/processed/beauty \
        --output-dir outputs/phase1_codebook \
        --run-rqvae
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np

from gr_lab.codebook_eval import (
    evaluate_codebook,
    render_codebook_comparison_markdown,
    save_semantic_ids,
)
from gr_lab.embeddings import encode_items_bge, fuse_text_and_collab_embeddings
from gr_lab.rq_kmeans import RQKMeans


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 codebook comparison experiments.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/beauty"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase1_codebook"))
    parser.add_argument("--bge-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--emb-path", type=Path, default=None, help="Reuse existing item_emb.npy if provided")
    parser.add_argument("--collab-emb-path", type=Path, default=None, help="Optional SASRec item_emb.npy for RedGR Innovation 1 fusion")
    parser.add_argument("--text-weight", type=float, default=0.5)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--run-rqvae", action="store_true", help="Also train PyTorch RQ-VAE for comparison")
    parser.add_argument("--rqvae-epochs", type=int, default=100)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    emb_path = args.emb_path or (args.output_dir / "item_emb.npy")

    if emb_path.exists():
        print(f"加载已有文本向量: {emb_path}")
        text_emb = np.load(emb_path)
    else:
        print(f"使用 {args.bge_model} 编码商品文本...")
        text_emb = encode_items_bge(args.data_dir / "item_meta.jsonl", model_name=args.bge_model)
        np.save(emb_path, text_emb)
        print(f"已保存文本向量: {emb_path} {text_emb.shape}")

    results: dict[str, dict] = {}

    # 1. Pure Text RQ-Kmeans
    t0 = time.perf_counter()
    rq_km = RQKMeans(n_layers=args.n_layers, codebook_size=args.codebook_size, random_state=42)
    km_codes, km_recon = rq_km.fit_encode(text_emb, add_disambiguation=True)
    km_time = time.perf_counter() - t0
    save_semantic_ids(km_codes, args.output_dir / "sid_rqkmeans.json")
    results["RQ-Kmeans (纯文本 BGE)"] = evaluate_codebook(
        text_emb, km_recon, km_codes[:, : args.n_layers], args.codebook_size, km_time
    )

    # 2. Optional RedGR Innovation 1: Text + Collaborative Fusion RQ-Kmeans
    if args.collab_emb_path and args.collab_emb_path.exists():
        collab_emb = np.load(args.collab_emb_path)
        fused_emb = fuse_text_and_collab_embeddings(text_emb, collab_emb, text_weight=args.text_weight)
        t0 = time.perf_counter()
        rq_km_fused = RQKMeans(n_layers=args.n_layers, codebook_size=args.codebook_size, random_state=42)
        fused_codes, fused_recon = rq_km_fused.fit_encode(fused_emb, add_disambiguation=True)
        fused_time = time.perf_counter() - t0
        save_semantic_ids(fused_codes, args.output_dir / "sid_rqkmeans_fused.json")
        results[f"RQ-Kmeans (文本+协同 w={args.text_weight})"] = evaluate_codebook(
            fused_emb, fused_recon, fused_codes[:, : args.n_layers], args.codebook_size, fused_time
        )

    # 3. Optional PyTorch RQ-VAE
    if args.run_rqvae:
        from gr_lab.rq_vae import train_rqvae

        t0 = time.perf_counter()
        vae_codes, vae_recon = train_rqvae(
            text_emb,
            n_layers=args.n_layers,
            codebook_size=args.codebook_size,
            epochs=args.rqvae_epochs,
        )
        vae_time = time.perf_counter() - t0
        save_semantic_ids(vae_codes, args.output_dir / "sid_rqvae.json")
        results["RQ-VAE (纯文本 BGE)"] = evaluate_codebook(
            text_emb, vae_recon, vae_codes[:, : args.n_layers], args.codebook_size, vae_time
        )

    md_table = render_codebook_comparison_markdown(results)
    print("\n=== Phase 1 码本 4 指标对比表 ===")
    print(md_table)

    (args.output_dir / "codebook_comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "codebook_comparison.md").write_text(md_table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
