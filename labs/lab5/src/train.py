"""Train a LoRA adapter on dialogue pairs and log cost.

Loss is computed only on assistant reply tokens. The forward pass keeps
the full sequence, but the language head runs on reply positions only,
which saves memory on a small GPU.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config
from .data import read_jsonl


def seq_loss(model, ids, labels):
    decoder = model.get_decoder()
    out = decoder(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]
    labels = labels[:, 1:]
    keep = labels != -100
    logits = model.get_output_embeddings()(hidden[keep])
    return F.cross_entropy(logits.float(), labels[keep])


def lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    part = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * part))


def make_batch(row, eos_id):
    ids = row["prompt_ids"] + row["ref_ids"] + [eos_id]
    labels = [-100] * len(row["prompt_ids"]) + row["ref_ids"] + [eos_id]
    return torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


def evaluate(model, rows, eos_id, max_rows=128):
    model.eval()
    losses = []
    with torch.inference_mode():
        for row in rows[:max_rows]:
            ids, labels = make_batch(row, eos_id)
            ids, labels = ids.to("cuda"), labels.to("cuda")
            losses.append(seq_loss(model, ids, labels).item())
    model.train()
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--val-rows", type=int, default=128)
    parser.add_argument("--out", default=str(config.ARTIFACTS / "lora"))
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    config.RESULTS.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(config.DATA / "train.jsonl")
    val_rows = read_jsonl(config.DATA / "val.jsonl")

    tok = AutoTokenizer.from_pretrained(config.MODEL)
    eos_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(config.MODEL, torch_dtype=torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.to("cuda")
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )

    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated() / 2**30
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(len(train_rows))

    history = []
    t0 = time.time()
    cursor = 0
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for group in opt.param_groups:
            group["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        n_tokens = 0
        for _ in range(args.grad_accum):
            if cursor >= len(order):
                order = rng.permutation(len(train_rows))
                cursor = 0
            row = train_rows[order[cursor]]
            cursor += 1
            ids, labels = make_batch(row, eos_id)
            ids, labels = ids.to("cuda"), labels.to("cuda")
            loss = seq_loss(model, ids, labels)
            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            n_tokens += int((labels != -100).sum())

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()

        if (step + 1) % args.log_every == 0:
            elapsed = time.time() - t0
            per_step = elapsed / (step + 1)
            entry = {
                "step": step + 1,
                "loss": round(step_loss, 4),
                "lr": lr,
                "tokens_per_step": n_tokens,
                "elapsed_s": round(elapsed, 1),
                "eta_min": round(per_step * (args.steps - step - 1) / 60, 1),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            history.append(entry)
            print(json.dumps(entry), flush=True)

        if args.val_every and (step + 1) % args.val_every == 0 and (step + 1) < args.steps:
            val_loss = evaluate(model, val_rows, eos_id, args.val_rows)
            print(json.dumps({"step": step + 1, "val_loss": round(val_loss, 4)}), flush=True)

    train_time = time.time() - t0
    val_loss = evaluate(model, val_rows, eos_id, args.val_rows)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30

    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)

    log = {
        "model": config.MODEL,
        "dataset": config.DATASET,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "method": "LoRA fp32",
        "rank": args.rank,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "lr": args.lr,
        "steps": args.steps,
        "micro_batch": 1,
        "grad_accum": args.grad_accum,
        "effective_batch": args.grad_accum,
        "warmup_steps": args.warmup,
        "max_len": config.MAX_LEN,
        "train_rows": len(train_rows),
        "val_rows": args.val_rows,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_share": round(trainable_params / total_params, 6),
        "train_time_s": round(train_time, 1),
        "sec_per_step": round(train_time / args.steps, 3),
        "peak_vram_alloc_gib": round(peak_alloc, 2),
        "peak_vram_reserved_gib": round(peak_reserved, 2),
        "vram_after_load_gib": round(mem_before, 2),
        "final_loss": history[-1]["loss"] if history else None,
        "val_loss": round(val_loss, 4),
        "history": history,
    }
    (config.RESULTS / "train_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in log.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
