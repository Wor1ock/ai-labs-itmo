"""Score predictions with BLEU-4 and METEOR and bootstrap the confidence intervals."""

import argparse
import json

import numpy as np
import sacrebleu
from nltk import download as nltk_download
from nltk.data import find as nltk_find
from nltk.translate.meteor_score import meteor_score

from . import config
from .data import read_jsonl

N_BOOT = 1000


def corpus_bleu(hyps, refs):
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize="13a").score


def meteor_list(rows):
    for pack in ("wordnet", "omw-1.4"):
        try:
            nltk_find(f"corpora/{pack}")
        except LookupError:
            nltk_download(pack, quiet=True)
    return np.array(
        [meteor_score([r["reference"].split()], r["prediction"].split()) for r in rows],
        dtype=float,
    )


def summarize(rows, idx):
    hyps = [rows[i]["prediction"] for i in idx]
    refs = [rows[i]["reference"] for i in idx]
    return corpus_bleu(hyps, refs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=str(config.RESULTS / "preds_base.jsonl"))
    parser.add_argument("--tuned", default=str(config.RESULTS / "preds_tuned.jsonl"))
    parser.add_argument("--out", default=str(config.RESULTS / "metrics.json"))
    parser.add_argument("--boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    base = read_jsonl(args.base)
    tuned = read_jsonl(args.tuned)
    assert [r["id"] for r in base] == [r["id"] for r in tuned], "id order differs"
    n = len(base)

    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, n, size=(args.boot, n))

    bleu_base = np.array([summarize(base, ix) for ix in idx])
    bleu_tuned = np.array([summarize(tuned, ix) for ix in idx])
    meteor_base_all = meteor_list(base)
    meteor_tuned_all = meteor_list(tuned)
    meteor_base = np.array([meteor_base_all[ix].mean() for ix in idx])
    meteor_tuned = np.array([meteor_tuned_all[ix].mean() for ix in idx])

    def ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    result = {
        "n": n,
        "bootstrap": args.boot,
        "bleu_tokenizer": "13a",
        "base": {
            "bleu4": round(corpus_bleu([r["prediction"] for r in base], [r["reference"] for r in base]), 4),
            "bleu4_ci": ci(bleu_base),
            "meteor": round(float(meteor_base_all.mean()), 4),
            "meteor_ci": ci(meteor_base),
            "pred_words": round(float(np.mean([len(r["prediction"].split()) for r in base])), 1),
        },
        "tuned": {
            "bleu4": round(corpus_bleu([r["prediction"] for r in tuned], [r["reference"] for r in tuned]), 4),
            "bleu4_ci": ci(bleu_tuned),
            "meteor": round(float(meteor_tuned_all.mean()), 4),
            "meteor_ci": ci(meteor_tuned),
            "pred_words": round(float(np.mean([len(r["prediction"].split()) for r in tuned])), 1),
        },
        "ref_words": round(float(np.mean([len(r["reference"].split()) for r in base])), 1),
        "delta": {
            "bleu4": round(float(bleu_tuned.mean() - bleu_base.mean()), 4),
            "bleu4_ci": ci(bleu_tuned - bleu_base),
            "meteor": round(float(meteor_tuned_all.mean() - meteor_base_all.mean()), 4),
            "meteor_ci": ci(meteor_tuned - meteor_base),
            "meteor_wins": round(float((meteor_tuned_all > meteor_base_all).mean()), 4),
            "empty_base": int(sum(not r["prediction"] for r in base)),
            "empty_tuned": int(sum(not r["prediction"] for r in tuned)),
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
