"""Build history-to-reply pairs from ultrachat_200k.

A pair is the dialogue history plus the last assistant reply.
The prompt uses the model chat template and ends with the assistant header.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from . import config


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_pair(tok, messages):
    """Return prompt ids, reference ids and texts, or None if the pair does not fit."""
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        return None
    ref = (messages[-1]["content"] or "").strip()
    if not ref:
        return None
    ref_ids = tok(ref, add_special_tokens=False)["input_ids"]
    if not ref_ids or len(ref_ids) > config.REF_MAX_TOKENS:
        return None

    hist = [m for m in messages[:-1] if m["role"] in ("user", "assistant")]
    hist = hist[-config.HISTORY_MAX_TURNS :]
    while hist and hist[-1]["role"] != "user":
        hist = hist[:-1]
    while hist:
        prompt_ids = tok.apply_chat_template(hist, tokenize=True, add_generation_prompt=True)
        if len(prompt_ids) + len(ref_ids) + 1 <= config.MAX_LEN:
            prompt_text = tok.apply_chat_template(hist, tokenize=False, add_generation_prompt=True)
            return prompt_ids, ref_ids, prompt_text, ref, len(hist)
        hist = hist[2:]
    return None


def collect(rows, tok, limit, scan):
    pairs = []
    for i, row in enumerate(rows):
        if i >= scan:
            break
        item = build_pair(tok, row["messages"])
        if item is None:
            continue
        prompt_ids, ref_ids, prompt_text, ref, n_hist = item
        pairs.append(
            {
                "id": len(pairs),
                "source_id": i,
                "prompt_ids": prompt_ids,
                "ref_ids": ref_ids,
                "prompt_text": prompt_text,
                "reference": ref,
                "n_hist": n_hist,
            }
        )
        if len(pairs) >= limit:
            break
    return pairs


def summarize(pairs):
    n_prompt = [len(p["prompt_ids"]) for p in pairs]
    n_ref = [len(p["ref_ids"]) for p in pairs]
    n_total = [len(p["prompt_ids"]) + len(p["ref_ids"]) + 1 for p in pairs]
    return {
        "n": len(pairs),
        "prompt_tokens_mean": round(sum(n_prompt) / len(n_prompt), 1),
        "prompt_tokens_max": max(n_prompt),
        "ref_tokens_mean": round(sum(n_ref) / len(n_ref), 1),
        "ref_tokens_max": max(n_ref),
        "total_tokens_mean": round(sum(n_total) / len(n_total), 1),
        "total_tokens_max": max(n_total),
        "hist_msgs_mean": round(sum(p["n_hist"] for p in pairs) / len(pairs), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebuild all files")
    args = parser.parse_args()

    config.DATA.mkdir(parents=True, exist_ok=True)
    meta_path = config.DATA / "meta.json"
    if meta_path.exists() and not args.force:
        print("data exists, skip. use --force to rebuild")
        print(meta_path.read_text(encoding="utf-8"))
        return

    tok = AutoTokenizer.from_pretrained(config.MODEL)
    train_ds = load_dataset(config.DATASET, split="train_sft").shuffle(seed=config.SEED)
    test_ds = load_dataset(config.DATASET, split="test_sft").shuffle(seed=config.SEED + 1)

    train_rows = train_ds.select(range(config.TRAIN_SCAN))
    val_rows = train_ds.select(range(config.TRAIN_SCAN, config.TRAIN_SCAN + config.VAL_SCAN))

    train = collect(train_rows, tok, config.N_TRAIN, config.TRAIN_SCAN)
    val = collect(val_rows, tok, config.N_VAL, config.VAL_SCAN)

    eval_pool = collect(test_ds, tok, config.N_EVAL + config.N_DEMO, config.EVAL_SCAN)
    eval_rows = eval_pool[: config.N_EVAL]
    demo_rows = eval_pool[config.N_EVAL : config.N_EVAL + config.N_DEMO]

    for name, rows in (
        ("train", train),
        ("val", val),
        ("eval", eval_rows),
        ("demo", demo_rows),
    ):
        write_jsonl(
            [
                {
                    "id": r["id"],
                    "source_id": r["source_id"],
                    "prompt_ids": r["prompt_ids"],
                    "ref_ids": r["ref_ids"],
                    "prompt_text": r["prompt_text"],
                    "reference": r["reference"],
                    "n_hist": r["n_hist"],
                }
                for r in rows
            ],
            config.DATA / f"{name}.jsonl",
        )

    meta = {
        "model": config.MODEL,
        "dataset": config.DATASET,
        "seed": config.SEED,
        "max_len": config.MAX_LEN,
        "ref_max_tokens": config.REF_MAX_TOKENS,
        "splits": {
            "train": summarize(train),
            "val": summarize(val),
            "eval": summarize(eval_rows),
            "demo": summarize(demo_rows),
        },
        "scanned_rows": {
            "train": config.TRAIN_SCAN,
            "val": config.VAL_SCAN,
            "eval": config.EVAL_SCAN,
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
