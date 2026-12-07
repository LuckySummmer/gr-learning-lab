"""Phase 1 Milestone 3b: Self-contained TIGER-T5 baseline with Trie-constrained Beam Search.

Reads the authoritative train/valid/test.jsonl + sid_rqkmeans.json (or sid_rqvae.json)
and evaluates Overall / Head / Tail Recall@5/10 and NDCG@5/10 via gr_lab.metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from gr_lab.metrics import compute_ranking_metrics


class PrefixTrie:
    """Prefix tree of valid Semantic ID token sequences for 100% valid constrained decoding."""

    def __init__(self, sequences: list[list[int]]) -> None:
        self.root: dict[int, Any] = {}
        for seq in sequences:
            node = self.root
            for tok in seq:
                node = node.setdefault(int(tok), {})

    def allowed_next_tokens(self, prefix: list[int]) -> list[int]:
        node = self.root
        for tok in prefix:
            if tok not in node:
                return []
            node = node[tok]
        return list(node.keys())


def build_sft_sequences(
    train_rows: list[dict[str, Any]],
    item_to_tokens: dict[int, list[str]],
    max_history: int = 20,
) -> list[tuple[str, str]]:
    """Expand train.jsonl via sliding windows into (history_sids, target_sid) pairs."""
    pairs: list[tuple[str, str]] = []
    for row in train_rows:
        seq = row["item_ids"]
        for end in range(1, len(seq)):
            hist = seq[max(0, end - max_history) : end]
            target = seq[end]
            src = " ".join(" ".join(item_to_tokens[i]) for i in hist)
            tgt = " ".join(item_to_tokens[target])
            pairs.append((src, tgt))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate TIGER-T5 baseline on Phase 1 split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/beauty"))
    parser.add_argument("--sid-path", type=Path, default=Path("outputs/phase1_codebook/sid_rqkmeans.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase1_tiger"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-beams", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import T5Config, T5ForConditionalGeneration
    except ImportError as exc:
        raise ImportError("请先安装 torch 与 transformers: pip install torch transformers") from exc

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sid_data = json.loads(args.sid_path.read_text(encoding="utf-8"))
    item_to_tokens = {int(k): v["tokens"] for k, v in sid_data.items()}
    tokens_to_item = {tuple(v["tokens"]): int(k) for k, v in sid_data.items()}

    # Build compact dedicated Semantic ID vocabulary (PAD=0, EOS=1, UNK=2, then all <a_i>/<b_i>/<c_i>/<d_i>)
    all_sid_tokens = sorted({t for toks in item_to_tokens.values() for t in toks})
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for tok in all_sid_tokens:
        vocab[tok] = len(vocab)
    id_to_vocab = {v: k for k, v in vocab.items()}

    def encode_str(text: str) -> list[int]:
        return [vocab.get(tok, 2) for tok in text.split()] + [1]

    train_rows = [json.loads(l) for l in (args.data_dir / "train.jsonl").open("r", encoding="utf-8") if l.strip()]
    test_rows = [json.loads(l) for l in (args.data_dir / "test.jsonl").open("r", encoding="utf-8") if l.strip()]
    item_group = json.loads((args.data_dir / "item_group.json").read_text(encoding="utf-8"))

    train_pairs = build_sft_sequences(train_rows, item_to_tokens)

    class TigerDataset(Dataset):
        def __init__(self, pairs: list[tuple[str, str]]) -> None:
            self.pairs = pairs

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, idx: int):
            src, tgt = self.pairs[idx]
            return encode_str(src), encode_str(tgt)

    def collate(batch):
        max_s = max(len(x[0]) for x in batch)
        max_t = max(len(x[1]) for x in batch)
        input_ids = torch.full((len(batch), max_s), 0, dtype=torch.long)
        labels = torch.full((len(batch), max_t), -100, dtype=torch.long)
        for i, (s, t) in enumerate(batch):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            labels[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        return input_ids, (input_ids != 0).long(), labels

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = T5Config(
        vocab_size=len(vocab),
        d_model=128,
        d_kv=32,
        d_ff=512,
        num_layers=4,
        num_decoder_layers=4,
        num_heads=4,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    model = T5ForConditionalGeneration(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(TigerDataset(train_pairs), batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, attn_mask, labels in loader:
            out = model(input_ids=input_ids.to(device), attention_mask=attn_mask.to(device), labels=labels.to(device))
            optimizer.zero_grad()
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())
        print(f"Epoch {epoch}/{args.epochs} - loss: {total_loss / max(1, len(loader)):.4f}")

    # Build PrefixTrie for valid 4-token Semantic IDs prefixed with decoder_start_token_id (0)
    valid_seqs = [[0] + [vocab[t] for t in toks] + [1] for toks in item_to_tokens.values()]
    trie = PrefixTrie(valid_seqs)

    def prefix_allowed_tokens_fn(_batch_id: int, input_ids_tensor: torch.Tensor) -> list[int]:
        allowed = trie.allowed_next_tokens(input_ids_tensor.tolist())
        return allowed if allowed else [1]

    model.eval()
    predictions: list[list[int]] = []
    targets: list[int] = []
    with torch.no_grad():
        for row in test_rows:
            hist = row["history"][-20:]
            src = " ".join(" ".join(item_to_tokens[i]) for i in hist)
            inp = torch.tensor([encode_str(src)], dtype=torch.long, device=device)
            gen = model.generate(
                input_ids=inp,
                max_new_tokens=5,
                num_beams=args.num_beams,
                num_return_sequences=args.num_beams,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            )
            preds: list[int] = []
            for seq in gen.cpu().tolist():
                toks = tuple(id_to_vocab[i] for i in seq if i not in (0, 1))
                iid = tokens_to_item.get(toks)
                if iid is not None and iid not in preds:
                    preds.append(iid)
            predictions.append(preds)
            targets.append(int(row["target"]))

    metrics = compute_ranking_metrics(predictions, targets, item_group["item_to_group"], ks=(5, 10))
    print("=== TIGER-T5 权威分母指标（整体 / 热门 / 长尾）===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    (args.output_dir / "tiger_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
