"""Unit tests for Phase 1: Amazon Beauty split, RQ-Kmeans, codebook eval, and ranking metrics."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np

from gr_lab.amazon_beauty import (
    build_leave_one_out_splits,
    load_amazon_interactions,
    load_amazon_metadata,
    save_phase1_splits,
)
from gr_lab.codebook_eval import (
    evaluate_codebook,
    format_semantic_id,
    render_codebook_comparison_markdown,
    save_semantic_ids,
)
from gr_lab.embeddings import fuse_text_and_collab_embeddings
from gr_lab.metrics import compute_ranking_metrics
from gr_lab.rq_kmeans import RQKMeans, assign_disambiguation_codes, assign_nearest


class TestPhase1Pipeline(unittest.TestCase):
    def test_leave_one_out_and_head_tail_no_leakage(self) -> None:
        # 5 users x 5 items -> all pass 3-core; items I0 is most frequent in train
        interactions = []
        items = ["B0001", "B0002", "B0003", "B0004", "B0005"]
        for u_idx in range(5):
            uid = f"U{u_idx}"
            # Put B0001 early so it always lands in train split
            order = [items[0], items[(u_idx + 1) % 4 + 1], items[(u_idx + 2) % 4 + 1], items[(u_idx + 3) % 4 + 1], items[(u_idx) % 4 + 1]]
            for step, iid in enumerate(order):
                interactions.append(
                    {
                        "raw_user_id": uid,
                        "raw_item_id": iid,
                        "rating": 5.0 if step % 2 == 0 else 3.0,
                        "timestamp": 1000 + step * 10,
                    }
                )

        metadata = {
            iid: {"raw_item_id": iid, "title": f"Serum {iid}", "brand": "TestBrand", "categories": ["Beauty"], "price": "$19", "description": "Hydrating"}
            for iid in items
        }

        splits = build_leave_one_out_splits(
            interactions,
            metadata=metadata,
            min_user_interactions=3,
            min_item_interactions=3,
            head_ratio=0.2,
        )

        self.assertEqual(splits["stats"]["num_users"], 5)
        self.assertEqual(splits["stats"]["num_items"], 5)
        self.assertEqual(splits["stats"]["num_head_items"], 1)
        self.assertEqual(splits["stats"]["num_tail_items"], 4)

        # Verify Leave-One-Out strictness: valid target is second-to-last, test target is last
        for tr, va, te in zip(splits["train"], splits["valid"], splits["test"]):
            self.assertEqual(va["history"], tr["item_ids"])
            self.assertEqual(te["history"], tr["item_ids"] + [va["target"]])
            self.assertNotIn(va["target"], tr["item_ids"])
            self.assertNotIn(te["target"], te["history"])

        # B0001 (index 0) appeared 5 times in train, so it must be the single head item
        self.assertEqual(splits["item_group"]["item_to_group"]["0"], "head")

        with tempfile.TemporaryDirectory() as tmp:
            paths = save_phase1_splits(splits, tmp)
            for key in ("train", "valid", "test", "item_meta", "item_group"):
                self.assertTrue(paths[key].exists())

            # Round-trip JSONL loader check
            raw_inter = Path(tmp) / "raw.jsonl"
            raw_inter.write_text(
                "\n".join(
                    json.dumps({"reviewerID": "U0", "asin": "B0001", "overall": 5.0, "unixReviewTime": 100})
                    for _ in range(2)
                ),
                encoding="utf-8",
            )
            loaded = load_amazon_interactions(raw_inter)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["raw_item_id"], "B0001")

            raw_meta = Path(tmp) / "meta.jsonl"
            raw_meta.write_text(json.dumps({"asin": "B0001", "title": "Cream", "categories": [["Beauty", "Skin"]]}) + "\n", encoding="utf-8")
            meta_loaded = load_amazon_metadata(raw_meta)
            self.assertEqual(meta_loaded["B0001"]["categories"], ["Beauty", "Skin"])

    def test_rq_kmeans_residual_decreases_mse_and_unique_4th_digit(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(120, 32)).astype(np.float32)

        rq1 = RQKMeans(n_layers=1, codebook_size=8, max_iter=30, random_state=42)
        _, recon1 = rq1.fit_encode(X, add_disambiguation=True)
        mse1 = float(np.square(X - recon1).mean())

        rq3 = RQKMeans(n_layers=3, codebook_size=8, max_iter=30, random_state=42)
        codes4, recon3 = rq3.fit_encode(X, add_disambiguation=True)
        mse3 = float(np.square(X - recon3).mean())

        # Multi-layer residual quantization must strictly reduce reconstruction MSE
        self.assertLess(mse3, mse1)
        self.assertEqual(codes4.shape, (120, 4))

        # 4th disambiguation digit guarantees 100% unique 4-digit Semantic IDs
        unique_4 = {tuple(row.tolist()) for row in codes4}
        self.assertEqual(len(unique_4), 120)

        metrics = evaluate_codebook(X, recon3, codes4[:, :3], codebook_size=8, elapsed_seconds=0.12)
        self.assertGreater(metrics["mean_utilization"], 0.5)
        md = render_codebook_comparison_markdown({"RQ-Kmeans": metrics})
        self.assertIn("RQ-Kmeans", md)

        self.assertEqual(format_semantic_id([1, 2, 3, 0]), ["<a_1>", "<b_2>", "<c_3>", "<d_0>"])

        with tempfile.TemporaryDirectory() as tmp:
            p = save_semantic_ids(codes4, Path(tmp) / "sid.json")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 120)

    def test_assign_nearest_and_disambiguation(self) -> None:
        X = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)
        centers = np.array([[0.1, 0.0], [9.9, 10.1]], dtype=np.float32)
        labels = assign_nearest(X, centers, batch_size=1)
        self.assertEqual(labels.tolist(), [0, 1])

        dup_codes = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6]], dtype=np.int64)
        disamb = assign_disambiguation_codes(dup_codes)
        self.assertEqual(disamb[:, 3].tolist(), [0, 1, 0])

    def test_embedding_fusion_preserves_unit_norm(self) -> None:
        rng = np.random.default_rng(7)
        t = rng.normal(size=(20, 16)).astype(np.float32)
        c = rng.normal(size=(20, 8)).astype(np.float32)
        fused = fuse_text_and_collab_embeddings(t, c, text_weight=0.6)
        self.assertEqual(fused.shape, (20, 24))
        norms = np.linalg.norm(fused, axis=1)
        np.testing.assert_allclose(norms, np.ones(20), atol=1e-5)

    def test_ranking_metrics_overall_head_tail(self) -> None:
        # User 0 (head target=1): hit at rank 1 -> Recall=1, NDCG=1.0
        # User 1 (tail target=2): hit at rank 2 -> Recall=1, NDCG=1/log2(3)
        # User 2 (tail target=3): miss -> Recall=0, NDCG=0
        preds = [[1, 2, 3], [9, 2, 3], [1, 2, 9]]
        targets = [1, 2, 3]
        groups = {"1": "head", "2": "tail", "3": "tail"}

        res = compute_ranking_metrics(preds, targets, groups, ks=(5, 10))
        self.assertAlmostEqual(res["head"]["Recall@5"], 1.0, places=5)
        self.assertAlmostEqual(res["head"]["NDCG@5"], 1.0, places=5)
        self.assertAlmostEqual(res["tail"]["Recall@5"], 0.5, places=5)
        self.assertAlmostEqual(res["tail"]["NDCG@5"], (1.0 / math.log2(3)) / 2.0, places=5)
        self.assertAlmostEqual(res["overall"]["Recall@10"], 2.0 / 3.0, places=5)


if __name__ == "__main__":
    unittest.main()
