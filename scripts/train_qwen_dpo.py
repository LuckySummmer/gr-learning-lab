"""Phase 2-W2 Step 2: Clean, Transformers-5-safe DPO Trainer with PEFT LoRA & curve plotting.

Uses `with model.disable_adapter():` so a single loaded SFT checkpoint serves as BOTH
the trainable policy model (LoRA on) and the frozen reference model (LoRA off) — cutting
GPU VRAM in half while computing the exact DPO objective:

    L_DPO = -log sigmoid( beta * ( (log pi(y_w|x) - log ref(y_w|x))
                                 - (log pi(y_l|x) - log ref(y_l|x)) ) )
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compute_sequence_logprobs(
    logits: Any,
    labels: Any,
) -> Any:
    """Sum token log-probabilities over non-masked (`labels != -100`) completion tokens."""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    token_log_probs = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_log_probs * mask).sum(dim=-1)


def dpo_loss_from_logprobs(
    policy_chosen_logps: Any,
    policy_rejected_logps: Any,
    ref_chosen_logps: Any,
    ref_rejected_logps: Any,
    beta: float = 0.1,
) -> tuple[Any, dict[str, float]]:
    """Exact DPO loss + monitoring metrics (chosen/rejected rewards, margin, accuracy)."""
    import torch.nn.functional as F

    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins).mean()

    metrics = {
        "loss": float(loss.detach().item()),
        "rewards/chosen": float(chosen_rewards.detach().mean().item()),
        "rewards/rejected": float(rejected_rewards.detach().mean().item()),
        "rewards/margins": float(margins.detach().mean().item()),
        "rewards/accuracies": float((margins.detach() > 0).float().mean().item()),
    }
    return loss, metrics


def save_dpo_curves(history: list[dict[str, float]], out_png: Path) -> None:
    """Plot DPO loss, reward margins, and reward accuracies to PNG."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    steps = [h["step"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(steps, [h["loss"] for h in history], marker="o", linewidth=2)
    axes[0].set_title("DPO Loss")
    axes[0].set_xlabel("Step")
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, [h["rewards/margins"] for h in history], marker="o", color="tab:green", linewidth=2)
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_title("Rewards Margin (Chosen - Rejected)")
    axes[1].set_xlabel("Step")
    axes[1].grid(alpha=0.3)

    axes[2].plot(steps, [h["rewards/accuracies"] for h in history], marker="o", color="tab:orange", linewidth=2)
    axes[2].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("Rewards Accuracy")
    axes[2].set_xlabel("Step")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen2.5 DPO with LoRA & frozen SFT reference.")
    parser.add_argument("--sft-ckpt", type=Path, default=Path("outputs/phase2_sft/qwen2.5_sft_ckpt"))
    parser.add_argument("--dpo-data", type=Path, default=Path("outputs/phase2_dpo/dpo_hard.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2_dpo/qwen2.5_dpo_hard_b0.1"))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--nll-weight", type=float, default=0.0, help="RPO NLL anchor weight on chosen")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"DPO 启动 | 数据: {args.dpo_data.name} | beta={args.beta} | lr={args.lr} | dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.sft_ckpt)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(args.sft_ckpt, dtype=dtype).to(device)
    base_model.config.use_cache = False

    # Semantic ID embeddings are already trained by SFT; LoRA on attention/MLP layers suffices for DPO
    # and allows zero-copy frozen reference forward via `model.disable_adapter()`.
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in args.dpo_data.open("r", encoding="utf-8") if l.strip()]
    print(f"加载 DPO 偏好对: {len(rows)} 条")

    def encode_pair(prompt: str, completion: str) -> tuple[list[int], list[int]]:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(completion, add_special_tokens=False) + [tokenizer.eos_token_id]
        max_p = args.max_length - len(c_ids)
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        return p_ids + c_ids, [-100] * len(p_ids) + c_ids

    class DPODataset(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            r = rows[idx]
            c_in, c_lab = encode_pair(r["prompt"], r["chosen"])
            r_in, r_lab = encode_pair(r["prompt"], r["rejected"])
            return {"c_in": c_in, "c_lab": c_lab, "r_in": r_in, "r_lab": r_lab}

    pad_id = tokenizer.pad_token_id

    def pad_batch(seqs: list[list[int]], pad_val: int) -> torch.Tensor:
        max_len = max(len(s) for s in seqs)
        return torch.tensor([s + [pad_val] * (max_len - len(s)) for s in seqs], dtype=torch.long)

    def collate_fn(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        c_in = pad_batch([b["c_in"] for b in batch], pad_id)
        c_lab = pad_batch([b["c_lab"] for b in batch], -100)
        r_in = pad_batch([b["r_in"] for b in batch], pad_id)
        r_lab = pad_batch([b["r_lab"] for b in batch], -100)
        return {
            "c_in": c_in,
            "c_mask": (c_in != pad_id).long(),
            "c_lab": c_lab,
            "r_in": r_in,
            "r_mask": (r_in != pad_id).long(),
            "r_lab": r_lab,
        }

    loader = DataLoader(DPODataset(), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    total_opt_steps = max(1, (len(loader) * args.epochs) // args.grad_accum)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_opt_steps * 0.1)),
        num_training_steps=total_opt_steps,
    )

    model.train()
    optimizer.zero_grad()
    global_step = 0
    accum_metrics: list[dict[str, float]] = []
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        for micro_step, batch in enumerate(loader, start=1):
            c_in, c_mask, c_lab = batch["c_in"].to(device), batch["c_mask"].to(device), batch["c_lab"].to(device)
            r_in, r_mask, r_lab = batch["r_in"].to(device), batch["r_mask"].to(device), batch["r_lab"].to(device)

            # 1. Frozen reference log-probs (LoRA adapter temporarily disabled)
            with torch.no_grad(), model.disable_adapter():
                ref_c_logits = model(input_ids=c_in, attention_mask=c_mask).logits
                ref_r_logits = model(input_ids=r_in, attention_mask=r_mask).logits
                ref_c_logps = compute_sequence_logprobs(ref_c_logits, c_lab)
                ref_r_logps = compute_sequence_logprobs(ref_r_logits, r_lab)

            # 2. Active policy log-probs (LoRA adapter enabled)
            pol_c_logits = model(input_ids=c_in, attention_mask=c_mask).logits
            pol_r_logits = model(input_ids=r_in, attention_mask=r_mask).logits
            pol_c_logps = compute_sequence_logprobs(pol_c_logits, c_lab)
            pol_r_logps = compute_sequence_logprobs(pol_r_logits, r_lab)

            loss, step_m = dpo_loss_from_logprobs(pol_c_logps, pol_r_logps, ref_c_logps, ref_r_logps, beta=args.beta)
            if args.nll_weight > 0:
                chosen_len = (c_lab[:, 1:] != -100).sum(dim=-1).clamp(min=1)
                nll_loss = (-pol_c_logps / chosen_len).mean()
                loss = loss + args.nll_weight * nll_loss
            (loss / args.grad_accum).backward()
            accum_metrics.append(step_m)

            if micro_step % args.grad_accum == 0 or micro_step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step == 1 or global_step % args.log_every == 0 or global_step == total_opt_steps:
                    avg = {
                        k: round(sum(m[k] for m in accum_metrics) / len(accum_metrics), 4)
                        for k in accum_metrics[0].keys()
                    }
                    avg["step"] = global_step
                    history.append(avg)
                    accum_metrics.clear()
                    print(
                        f"Epoch {epoch} | Step {global_step}/{total_opt_steps} | "
                        f"loss={avg['loss']:.4f} | margin={avg['rewards/margins']:.4f} | "
                        f"acc={avg['rewards/accuracies']:.4f} | "
                        f"chosen={avg['rewards/chosen']:.4f} | rejected={avg['rewards/rejected']:.4f}"
                    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    (args.output_dir / "dpo_metrics_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_dpo_curves(history, args.output_dir / "dpo_curves.png")
    print(f"\n=== DPO 合并权重与监控曲线已保存至: {args.output_dir} ===")


if __name__ == "__main__":
    main()
