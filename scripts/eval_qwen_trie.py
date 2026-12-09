"""Phase 2 Full-Scale Batched Trie-constrained Beam Search Evaluator (8-12x faster).

Uses left-padding batched generation (`padding_side="left"`, `batch_size=16/32`) so all
prompts in a batch share the exact same `prompt_len = inputs["input_ids"].shape[1]`,
keeping `SemanticIDTrie.make_prefix_allowed_tokens_fn(prompt_len)` 100% aligned.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tqdm import tqdm

from gr_lab.llm_sft_data import build_eval_prompt, load_semantic_id_map
from gr_lab.metrics import compute_ranking_metrics
from gr_lab.trie import SemanticIDTrie


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched Trie-constrained Beam Search evaluation.")
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/beauty"))
    parser.add_argument("--sid-path", type=Path, default=Path("outputs/phase1_codebook/sid_rqkmeans_fused.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--beams", type=int, nargs="+", default=[10])
    parser.add_argument("--batch-size", type=int, default=16, help="16-32 on A100/4090, 8-16 on L4/T4")
    parser.add_argument("--max-eval", type=int, default=0, help="0 = full 22,363 test users; >0 = subset")
    parser.add_argument("--max-history", type=int, default=20)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.ckpt_dir, dtype=dtype).to(device)
    model.eval()

    item_to_sid, sid_to_item, _ = load_semantic_id_map(args.sid_path)
    valid_token_seqs = [
        tokenizer.encode(sid_str, add_special_tokens=False)
        for sid_str in item_to_sid.values()
    ]
    trie = SemanticIDTrie(valid_token_seqs, eos_token_id=tokenizer.eos_token_id)

    test_rows = [json.loads(l) for l in (args.data_dir / "test.jsonl").open("r", encoding="utf-8") if l.strip()]
    if args.max_eval > 0 and len(test_rows) > args.max_eval:
        test_rows = test_rows[: args.max_eval]
    item_group = json.loads((args.data_dir / "item_group.json").read_text(encoding="utf-8"))

    prompts = [build_eval_prompt(r["history"], item_to_sid, max_history=args.max_history) for r in test_rows]
    targets = [int(r["target"]) for r in test_rows]

    pareto_rows = []
    all_reports = {}

    for num_beams in args.beams:
        predictions: list[list[int]] = []
        valid_count = 0
        total_generated = 0
        t0 = time.perf_counter()

        with torch.no_grad():
            for start in tqdm(range(0, len(prompts), args.batch_size), desc=f"Beam={num_beams} (bs={args.batch_size})"):
                batch_prompts = prompts[start : start + args.batch_size]
                inputs = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=248,
                ).to(device)
                prompt_len = inputs["input_ids"].shape[1]

                gen = model.generate(
                    **inputs,
                    max_new_tokens=5,
                    num_beams=num_beams,
                    num_return_sequences=num_beams,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    prefix_allowed_tokens_fn=trie.make_prefix_allowed_tokens_fn(prompt_len),
                )

                # Reshape [B * num_beams, seq_len] -> per-user beams
                gen_new = gen[:, prompt_len:].cpu().tolist()
                for b_idx in range(len(batch_prompts)):
                    user_beams = gen_new[b_idx * num_beams : (b_idx + 1) * num_beams]
                    preds: list[int] = []
                    for seq in user_beams:
                        cleaned = [t for t in seq if t != tokenizer.eos_token_id and t != tokenizer.pad_token_id]
                        sid_str = tokenizer.decode(cleaned, skip_special_tokens=False).replace(" ", "")
                        total_generated += 1
                        iid = sid_to_item.get(sid_str)
                        if iid is not None:
                            valid_count += 1
                            if iid not in preds:
                                preds.append(iid)
                    predictions.append(preds)

        elapsed = time.perf_counter() - t0
        ms_per_user = (elapsed / max(1, len(test_rows))) * 1000.0
        valid_rate = valid_count / max(1, total_generated)
        metrics = compute_ranking_metrics(predictions, targets, item_group["item_to_group"], ks=(5, 10))
        all_reports[f"beam_{num_beams}"] = {
            "metrics": metrics,
            "valid_id_rate": round(valid_rate, 6),
            "ms_per_user": round(ms_per_user, 2),
            "eval_users": len(test_rows),
            "batch_size": args.batch_size,
        }
        pareto_rows.append(
            f"| Beam={num_beams} | {metrics['overall']['Recall@10']:.4f} | {metrics['overall']['NDCG@10']:.4f} | "
            f"{metrics['head']['NDCG@10']:.4f} | {metrics['tail']['NDCG@10']:.4f} | "
            f"{valid_rate*100:.2f}% | {ms_per_user:.1f} ms |"
        )

    md_lines = [
        f"| Beam Size (N={len(test_rows)}) | Overall Recall@10 | Overall NDCG@10 | Head NDCG@10 | Tail NDCG@10 | 合法 ID 率 | 均摊耗时 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        *pareto_rows,
    ]
    md = "\n".join(md_lines)
    print(f"\n=== Trie 约束解码评测表 ({args.ckpt_dir.name}) ===")
    print(md)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "eval_report.json").write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "eval_table.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
