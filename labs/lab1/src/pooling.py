import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def mean_pooling(hidden, mask):
    """Average token states over non-padding tokens. hidden: [b, s, h], mask: [b, s]."""
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def cls_pooling(hidden, mask):
    """Take the state of the first token ([CLS])."""
    return hidden[:, 0]


POOLINGS = {"mean": mean_pooling, "cls": cls_pooling}


def load_encoder(name=MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    return tok, model


@torch.no_grad()
def embed(texts, tok, model, poolings=("mean", "cls"), batch_size=64, max_length=128):
    """Run the frozen encoder once and return {pooling: array [n, hidden]}."""
    out = {p: [] for p in poolings}
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt")
        hidden = model(**enc).last_hidden_state
        for p in poolings:
            out[p].append(POOLINGS[p](hidden, enc["attention_mask"]).numpy())
    return {p: np.concatenate(v) for p, v in out.items()}
