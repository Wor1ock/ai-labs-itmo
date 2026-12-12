"""Encode the FiQA corpus and queries with e5-small-v2 on GPU."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "intfloat/e5-small-v2"
OUT = Path("out")
DOC_MAX_LEN = 512
QUERY_MAX_LEN = 64
BATCH = 128
HF_REPO = "mteb/fiqa"


def read_jsonl(name):
    path = hf_hub_download(repo_id=HF_REPO, filename=name, repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


@torch.inference_mode()
def encode(texts, prefix, tokenizer, model, max_len):
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    start = time.time()
    for i in range(0, len(texts), BATCH):
        batch = [prefix + text for text in texts[i : i + BATCH]]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc = {key: value.to("cuda") for key, value in enc.items()}
        vec = mean_pool(model(**enc).last_hidden_state, enc["attention_mask"])
        vec = torch.nn.functional.normalize(vec, dim=-1)
        out[i : i + BATCH] = vec.cpu().numpy()
        if i % (BATCH * 25) == 0:
            done = i + len(batch)
            rate = done / (time.time() - start)
            print(f"{done}/{len(texts)} {rate:.0f} txt/s", flush=True)
    return out


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    print(
        f"torch {torch.__version__}, cuda {torch.version.cuda}, "
        f"gpu {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    OUT.mkdir(exist_ok=True)

    corpus = read_jsonl("corpus.jsonl")
    queries = read_jsonl("queries.jsonl")
    qrels = {split: read_jsonl(f"qrels/{split}.jsonl") for split in ("dev", "test")}
    print(f"corpus {len(corpus)}, queries {len(queries)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to("cuda").eval()

    doc_texts = [f"{row.get('title', '')} {row['text']}".strip() for row in corpus]
    t0 = time.time()
    doc_vecs = encode(doc_texts, "passage: ", tokenizer, model, DOC_MAX_LEN)
    doc_time = time.time() - t0

    text_by_id = {row["_id"]: row["text"] for row in queries}
    query_ids = sorted(
        {row["query-id"] for row in qrels["dev"]}
        | {row["query-id"] for row in qrels["test"]}
    )
    t0 = time.time()
    query_vecs = encode(
        [text_by_id[qid] for qid in query_ids], "query: ", tokenizer, model, QUERY_MAX_LEN
    )
    query_time = time.time() - t0

    np.save(OUT / "doc_dense.npy", doc_vecs)
    np.save(OUT / "query_dense.npy", query_vecs)
    np.savez(
        OUT / "ids.npz",
        doc_ids=np.array([row["_id"] for row in corpus]),
        query_ids=np.array(query_ids),
        **{
            f"{split}_{key}": np.array([row[col] for row in rows])
            for split, rows in qrels.items()
            for key, col in (
                ("q", "query-id"),
                ("d", "corpus-id"),
                ("s", "score"),
            )
        },
    )

    meta = {
        "model": MODEL_NAME,
        "dim": int(doc_vecs.shape[1]),
        "documents": int(doc_vecs.shape[0]),
        "queries": int(query_vecs.shape[0]),
        "doc_max_len": DOC_MAX_LEN,
        "query_max_len": QUERY_MAX_LEN,
        "batch": BATCH,
        "dtype": "float32",
        "normalized": True,
        "prefixes": {"doc": "passage: ", "query": "query: "},
        "doc_seconds": round(doc_time, 1),
        "query_seconds": round(query_time, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
