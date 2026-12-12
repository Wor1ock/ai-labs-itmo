"""Ranking metrics and score fusion for the hybrid search lab."""

import numpy as np


def ndcg_at_k(ranking, relevant, k=10):
    gains = [1.0 if doc in relevant else 0.0 for doc in ranking[:k]]
    dcg = sum(gain / np.log2(i + 2) for i, gain in enumerate(gains))
    ideal = [1.0] * min(len(relevant), k)
    idcg = sum(gain / np.log2(i + 2) for i, gain in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr_at_k(ranking, relevant, k=10):
    for i, doc in enumerate(ranking[:k]):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranking, relevant, k=10):
    relevant = set(relevant)
    if not relevant:
        return 0.0
    return len(set(ranking[:k]) & relevant) / len(relevant)


def evaluate(rankings, qrels, k=10):
    """Per-query metric values for the queries present in both mappings."""
    rows = []
    for qid, ranking in rankings.items():
        relevant = qrels[qid]
        rows.append(
            (
                ndcg_at_k(ranking, relevant, k),
                mrr_at_k(ranking, relevant, k),
                recall_at_k(ranking, relevant, k),
            )
        )
    return np.array(rows, dtype=np.float64)


def summarize(scores):
    """Mean and 95% bootstrap interval over queries."""
    rng = np.random.default_rng(42)
    n = len(scores)
    idx = rng.integers(0, n, (1000, n))
    means = scores[idx].mean(axis=0)
    lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    return {
        name: {"mean": scores[:, i].mean(), "lo": lo[i], "hi": hi[i]}
        for i, name in enumerate(("ndcg", "mrr", "recall"))
    }


def fuse(dense_ids, dense_scores, sparse_ids, sparse_scores, alpha, top_k=100):
    """Min-max fusion of two candidate lists; a missing candidate scores -1."""
    def scale(scores):
        lo, hi = scores.min(), scores.max()
        if hi - lo < 1e-12:
            return np.ones_like(scores)
        return (scores - lo) / (hi - lo)

    d = dict(zip(dense_ids, scale(np.asarray(dense_scores, dtype=np.float64))))
    s = dict(zip(sparse_ids, scale(np.asarray(sparse_scores, dtype=np.float64))))
    fused = {}
    for doc in d.keys() | s.keys():
        fused[doc] = alpha * d.get(doc, -1.0) + (1 - alpha) * s.get(doc, -1.0)
    order = sorted(fused, key=fused.get, reverse=True)
    return order[:top_k]


def rrf(dense_ids, sparse_ids, top_k=100, k=60):
    """Reciprocal rank fusion of two candidate lists."""
    fused = {}
    for ids in (dense_ids, sparse_ids):
        for rank, doc in enumerate(ids):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank + 1)
    order = sorted(fused, key=fused.get, reverse=True)
    return order[:top_k]
