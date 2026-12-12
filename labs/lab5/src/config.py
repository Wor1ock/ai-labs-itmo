"""Paths and shared settings for lab 5."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET = "HuggingFaceH4/ultrachat_200k"
SEED = 42

MAX_LEN = 768
REF_MAX_TOKENS = 250
HISTORY_MAX_TURNS = 12

N_TRAIN = 10000
N_VAL = 500
N_EVAL = 200
N_DEMO = 5

TRAIN_SCAN = 60000
VAL_SCAN = 4000
EVAL_SCAN = 6000
