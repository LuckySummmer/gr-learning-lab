"""Phase 1 Milestone 3a: SASRec baseline via RecBole on the authoritative Leave-One-Out split.

Also exports `sasrec_item_emb.npy` (aligned with item_id 0..N-1) for RedGR Innovation 1 fusion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from gr_lab.metrics import compute_ranking_metrics


def export_recbole_inter(data_dir: Path, recbole_dir: Path, dataset_name: str = "beauty_gr") -> Path:
    """Export authoritative train/valid/test.jsonl into RecBole .inter format (1-indexed IDs)."""
    ds_dir = recbole_dir / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    inter_path = ds_dir / f"{dataset_name}.inter"

    test_rows = [json.loads(l) for l in (data_dir / "test.jsonl").open("r", encoding="utf-8") if l.strip()]
    train_rows = {
        r["user_id"]: r for r in (json.loads(l) for l in (data_dir / "train.jsonl").open("r", encoding="utf-8") if l.strip())
    }
    valid_rows = {
        r["user_id"]: r for r in (json.loads(l) for l in (data_dir / "valid.jsonl").open("r", encoding="utf-8") if l.strip())
    }

    with inter_path.open("w", encoding="utf-8") as f:
        f.write("user_id:token\titem_id:token\ttimestamp:float\n")
        for t_row in test_rows:
            uid = t_row["user_id"]
            tr = train_rows[uid]
            va = valid_rows[uid]
            for iid, ts in zip(tr["item_ids"], tr["timestamps"]):
                f.write(f"{uid}\t{iid}\t{ts}\n")
            f.write(f"{uid}\t{va['target']}\t{va['target_timestamp']}\n")
            f.write(f"{uid}\t{t_row['target']}\t{t_row['target_timestamp']}\n")
    return inter_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SASRec (RecBole) on authoritative Beauty split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/beauty"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase1_sasrec"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--embedding-size", type=int, default=64)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    recbole_dir = args.output_dir / "recbole_data"
    export_recbole_inter(args.data_dir, recbole_dir)

    try:
        import torch
        from recbole.config import Config
        from recbole.data import create_dataset, data_preparation
        from recbole.model.sequential_recommender import SASRec
        from recbole.trainer import Trainer
    except ImportError as exc:
        raise ImportError("请先安装 recbole 与 torch: pip install recbole torch") from exc

    config_dict = {
        "data_path": str(recbole_dir),
        "dataset": "beauty_gr",
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "TIME_FIELD": "timestamp",
        "load_col": {"inter": ["user_id", "item_id", "timestamp"]},
        "MAX_ITEM_LIST_LENGTH": 50,
        "eval_args": {"split": {"LS": "valid_and_test"}, "order": "TO", "mode": "full"},
        "metrics": ["Recall", "NDCG"],
        "topk": [5, 10],
        "valid_metric": "NDCG@10",
        "epochs": args.epochs,
        "hidden_size": args.embedding_size,
        "seed": 42,
    }
    config = Config(model="SASRec", dataset="beauty_gr", config_dict=config_dict)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model = SASRec(config, train_data.dataset).to(config["device"])
    trainer = Trainer(config, model)
    trainer.fit(train_data, valid_data, show_progress=True)
    recbole_test_result = trainer.evaluate(test_data, show_progress=True)
    print("RecBole Test Result:", recbole_test_result)

    # Export item embeddings aligned to authoritative item_id 0..N-1 for RedGR Innovation 1 fusion
    item_group = json.loads((args.data_dir / "item_group.json").read_text(encoding="utf-8"))
    num_items = int(item_group["num_items"])
    raw_weights = model.item_embedding.weight.detach().cpu().numpy()
    aligned_emb = np.zeros((num_items, raw_weights.shape[1]), dtype=np.float32)
    token2id = dataset.field2token_id["item_id"]
    for iid in range(num_items):
        internal_id = token2id.get(str(iid))
        if internal_id is not None:
            aligned_emb[iid] = raw_weights[internal_id]

    emb_out = args.output_dir / "sasrec_item_emb.npy"
    np.save(emb_out, aligned_emb)
    print(f"已导出 SASRec 协同向量用于码本融合: {emb_out} {aligned_emb.shape}")

    # Evaluate per-user top-10 predictions using authoritative gr_lab.metrics (Overall / Head / Tail)
    id2token = dataset.field2id_token["item_id"]
    user_id2token = dataset.field2id_token["user_id"]
    model.eval()
    preds_by_uid: dict[int, list[int]] = {}
    with torch.no_grad():
        for interaction, _, positive_u, _ in test_data:
            scores = model.full_sort_predict(interaction.to(config["device"]))
            scores = scores.view(-1, dataset.item_num)
            scores[:, 0] = -1e9
            topk_idx = torch.topk(scores, k=10, dim=1).indices.cpu().numpy()
            uids = interaction[dataset.uid_field].cpu().numpy()
            for row_uid, row_top in zip(uids, topk_idx):
                orig_uid = int(user_id2token[int(row_uid)])
                preds_by_uid[orig_uid] = [int(id2token[int(tok)]) for tok in row_top if id2token[int(tok)] != "[PAD]"]

    test_rows = [json.loads(l) for l in (args.data_dir / "test.jsonl").open("r", encoding="utf-8") if l.strip()]
    predictions = [preds_by_uid.get(r["user_id"], []) for r in test_rows]
    targets = [int(r["target"]) for r in test_rows]
    metrics = compute_ranking_metrics(predictions, targets, item_group["item_to_group"], ks=(5, 10))
    print("=== SASRec 权威分母指标（整体 / 热门 / 长尾）===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    (args.output_dir / "sasrec_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
