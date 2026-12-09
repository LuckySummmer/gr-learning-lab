"""Phase 2 Full-Scale SFT Trainer: Qwen2.5-1.5B Vocab Expansion + LoRA + Auto Checkpoint Resume.

Engineering upgrades for full-scale runs (Colab A100/L4 or AutoDL 4090):
  1. Periodic checkpoint saving (`save_steps=1000`, `save_total_limit=2`) + `--resume` auto-recovery.
  2. Strict Held-out split (`--max-samples 200000`, leaving tail of sft_train.jsonl for DPO mining).
  3. Transformers 5.x clean API (`dtype=`, `warmup_steps=`) + SFT loss curve saving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def save_loss_curve(log_history: list[dict[str, Any]], out_png: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pts = [(x["step"], x["loss"]) for x in log_history if "loss" in x and "step" in x]
    if not pts:
        return
    steps, losses = zip(*pts)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, losses, linewidth=2)
    ax.set_title("Qwen2.5-1.5B LoRA SFT Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def find_latest_checkpoint(run_dir: Path) -> str | None:
    if not run_dir.exists():
        return None
    ckpts = sorted(
        [p for p in run_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-scale Qwen2.5 LoRA SFT with auto checkpoint resume.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--sft-data", type=Path, default=Path("outputs/phase2_sft/sft_train.jsonl"))
    parser.add_argument("--sid-tokens", type=Path, default=Path("outputs/phase2_sft/sid_tokens.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2_sft_full/qwen2.5_sft_ckpt"))
    parser.add_argument("--max-samples", type=int, default=200000, help="200k for SFT (leaves ~33.8k Held-out for DPO); 0=all")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16, help="16 for A100/4090, 8 for L4")
    parser.add_argument("--grad-accum", type=int, default=2, help="Effective batch = batch_size * grad_accum = 32")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing if VRAM is tight")
    parser.add_argument("--resume", action="store_true", help="Auto-resume from latest checkpoint-* if present")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'} | 精度: {dtype} | batch={args.batch_size}x{args.grad_accum}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sid_tokens: list[str] = json.loads(args.sid_tokens.read_text(encoding="utf-8"))
    orig_vocab_size = len(tokenizer)
    num_added = tokenizer.add_tokens(sid_tokens)
    print(f"扩词表完成: 原词表 {orig_vocab_size} -> 新词表 {len(tokenizer)} (+{num_added} 个 Semantic ID Token)")
    assert len(tokenizer.encode(sid_tokens[0], add_special_tokens=False)) == 1

    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype)
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["embed_tokens", "lm_head"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in args.sft_data.open("r", encoding="utf-8") if l.strip()]
    if args.max_samples > 0 and len(rows) > args.max_samples:
        rows = rows[: args.max_samples]
    print(f"加载 SFT 训练样本: {len(rows)} 条")

    class SFTDataset(Dataset):
        def __init__(self, records: list[dict[str, Any]]) -> None:
            self.records = records

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            rec = self.records[idx]
            prompt_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
            comp_ids = tokenizer.encode(rec["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
            max_prompt = args.max_length - len(comp_ids)
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[-max_prompt:]
            return {
                "input_ids": prompt_ids + comp_ids,
                "labels": [-100] * len(prompt_ids) + comp_ids,
            }

    pad_id = tokenizer.pad_token_id

    def collate_fn(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attn_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad_n)
            attn_mask.append([1] * len(f["input_ids"]) + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    run_dir = args.output_dir.parent / "sft_runs"
    resume_ckpt = find_latest_checkpoint(run_dir) if args.resume else None
    if resume_ckpt:
        print(f"检测到历史断点，自动续训: {resume_ckpt}")

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        bf16=use_bf16,
        fp16=not use_bf16 and torch.cuda.is_available(),
        logging_steps=50,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        gradient_checkpointing=args.grad_ckpt,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=SFTDataset(rows),
        data_collator=collate_fn,
    )
    trainer.train(resume_from_checkpoint=resume_ckpt)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    (args.output_dir / "sft_log_history.json").write_text(
        json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_loss_curve(trainer.state.log_history, args.output_dir / "sft_loss_curve.png")
    print(f"=== 全量 Qwen2.5 LoRA SFT 合并权重已保存至: {args.output_dir} ===")


if __name__ == "__main__":
    main()
