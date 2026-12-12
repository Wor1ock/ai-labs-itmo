"""Generate answers with the base model or with a LoRA adapter.

Decoding is greedy: no sampling, no beams. Both models use the same settings.
"""

import argparse
import json
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config
from .data import read_jsonl


def load_model(adapter):
    tok = AutoTokenizer.from_pretrained(config.MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(config.MODEL, torch_dtype=torch.float32)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.to("cuda")
    model.eval()
    return tok, model


@torch.inference_mode()
def run(rows, tok, model, max_new_tokens, batch_size):
    preds = []
    t0 = time.time()
    new_tokens = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        enc = tok(
            [r["prompt_text"] for r in chunk],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tok.eos_token_id,
        )
        new = out[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        new_tokens += int(new.numel())
        for row, text in zip(chunk, texts):
            preds.append(
                {
                    "id": row["id"],
                    "reference": row["reference"],
                    "prediction": text.strip(),
                    "n_ref_tokens": len(row["ref_ids"]),
                }
            )
        done = min(start + batch_size, len(rows))
        rate = new_tokens / max(time.time() - t0, 1e-6)
        print(f"{done}/{len(rows)} rows, {rate:.1f} tok/s", flush=True)
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="eval", choices=["eval", "demo"])
    parser.add_argument("--adapter", default="", help="path to LoRA adapter, empty for base")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = read_jsonl(config.DATA / f"{args.split}.jsonl")
    if args.limit:
        rows = rows[: args.limit]

    torch.manual_seed(config.SEED)
    tok, model = load_model(args.adapter)

    t0 = time.time()
    preds = run(rows, tok, model, args.max_new_tokens, args.batch_size)
    elapsed = time.time() - t0

    config.RESULTS.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in preds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "split": args.split,
        "adapter": args.adapter or None,
        "rows": len(preds),
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "decoding": "greedy",
        "time_s": round(elapsed, 1),
        "gen_tokens_per_s": round(sum(len(p["prediction"].split()) for p in preds) / elapsed, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    tag = "tuned" if args.adapter else "base"
    (config.RESULTS / f"gen_{args.split}_{tag}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
