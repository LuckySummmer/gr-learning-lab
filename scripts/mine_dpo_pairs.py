"""Phase 2 Full-Scale Batched Held-out Hard-Negative Miner (8-12x faster + incremental flush + resume).

Mines from `sft_train.jsonl[start_idx : start_idx + num_samples]` in batches with left-padding,
incrementally flushing each batch to disk so interrupted runs never lose progress.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from tqdm import tqdm

from gr_lab.dpo_data import sample_random_negative, select_hard_negative
from gr_lab.llm_sft_data import load_semantic_id_map
from gr_lab.trie import SemanticIDTrie


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched Held-out Hard-DPO & Random-DPO miner with resume.")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/phase2_sft_full/qwen2.5_sft_ckpt"))
    parser.add_argument("--sft-data", type=Path, default=Path("outputs/phase2_sft/sft_train.jsonl"))
    parser.add_argument("--sid-path", type=Path, default=Path("outputs/phase1_codebook/sid_rqkmeans_fused.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2_dpo_full"))
    parser.add_argument("--start-idx", type=int, default=200000, help="Held-out offset (disjoint from SFT 0..199999)")
    parser.add_argument("--num-samples", type=int, default=12000, help="Number of Held-out prompts to mine")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--resume", action="store_true", help="Resume by skipping already written lines")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.output_dir.mkdir(parents=True, exist_ok=True)
    hard_path = args.output_dir / "dpo_hard.jsonl"
    rand_path = args.output_dir / "dpo_random.jsonl"

    already_done = 0
    if args.resume and hard_path.exists():
        already_done = sum(1 for _ in hard_path.open("r", encoding="utf-8") if _.strip())
        print(f"断点续挖: 已有 {already_done} 条偏好对，将跳过并继续追加。")
    else:
        hard_path.unlink(missing_ok=True)
        rand_path.unlink(missing_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.ckpt_dir, dtype=dtype).to(device)
    model.eval()

    item_to_sid, _, _ = load_semantic_id_map(args.sid_path)
    all_sids = list(item_to_sid.values())
    valid_sids = set(all_sids)

    valid_token_seqs = [tokenizer.encode(sid_str, add_special_tokens=False) for sid_str in all_sids]
    trie = SemanticIDTrie(valid_token_seqs, eos_token_id=tokenizer.eos_token_id)

    effective_start = args.start_idx + already_done
    remaining_target = max(0, args.num_samples - already_done)
    heldout_rows = []
    with args.sft_data.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < effective_start:
                continue
            if len(heldout_rows) >= remaining_target:
                break
            if line.strip():
                heldout_rows.append(json.loads(line))

    print(f"从 Held-out 切片 [{effective_start}, {effective_start + len(heldout_rows)}) 批量挖掘 (bs={args.batch_size})...")
    rng = random.Random(args.seed + already_done)
    prefix_stats: Counter[int] = Counter()
    written = 0

    with (
        hard_path.open("a", encoding="utf-8") as f_hard,
        rand_path.open("a", encoding="utf-8") as f_rand,
        torch.no_grad(),
    ):
        for start in tqdm(range(0, len(heldout_rows), args.batch_size), desc=f"Mining Beam={args.num_beams}"):
            batch_rows = heldout_rows[start : start + args.batch_size]
            batch_prompts = [r["prompt"] for r in batch_rows]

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
                num_beams=args.num_beams,
                num_return_sequences=args.num_beams,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                prefix_allowed_tokens_fn=trie.make_prefix_allowed_tokens_fn(prompt_len),
            )

            gen_new = gen[:, prompt_len:].cpu().tolist()
            for b_idx, row in enumerate(batch_rows):
                chosen = row["completion"]
                user_beams = gen_new[b_idx * args.num_beams : (b_idx + 1) * args.num_beams]
                beam_cands = []
                for seq in user_beams:
                    cleaned = [t for t in seq if t != tokenizer.eos_token_id and t != tokenizer.pad_token_id]
                    beam_cands.append(tokenizer.decode(cleaned, skip_special_tokens=False).replace(" ", ""))

                hard_rej, prefix_len = select_hard_negative(beam_cands, chosen, valid_sids=valid_sids)
                if hard_rej is None:
                    continue
                rand_rej = sample_random_negative(all_sids, chosen, rng)
                prefix_stats[prefix_len] += 1
                written += 1

                f_hard.write(
                    json.dumps(
                        {
                            "prompt": row["prompt"],
                            "chosen": chosen,
                            "rejected": hard_rej,
                            "shared_prefix_len": prefix_len,
                            "task": row.get("task", "next_item"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f_rand.write(
                    json.dumps(
                        {
                            "prompt": row["prompt"],
                            "chosen": chosen,
                            "rejected": rand_rej,
                            "shared_prefix_len": 0,
                            "task": row.get("task", "next_item"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f_hard.flush()
            f_rand.flush()

    shared_ge1 = sum(v for k, v in prefix_stats.items() if k >= 1)
    print("\n=== Phase 2 全量偏好对挖掘完成 ===")
    print(f"  - 本次新增: {written} 条 | 累计总计: {already_done + written} 条")
    print(f"  - 本次共享前缀分布: {dict(sorted(prefix_stats.items()))}")
    if written > 0:
        print(f"  - 共享 >=1 位前缀占比: {shared_ge1 / written * 100:.2f}%")


if __name__ == "__main__":
    main()
