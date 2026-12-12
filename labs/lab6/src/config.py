"""Paths and shared settings for lab 6."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ENV_FILE = ROOT / "openrouter.env"

CORPUS_ROOT = Path(os.environ.get("LAB6_CORPUS", r"D:\documents\work\эдвайзинг\advising"))

BASE_URL = "https://openrouter.ai/api/v1"

# Free models on OpenRouter change often. The list is a preference order:
# the first model that exists and answers a probe request is used.
PREFERRED_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "meta/muse-ember-1.1:free",
    "recursive/flint-v1.1:free",
]

MAX_STEPS = 8
MAX_TOKENS = 2000
TEMPERATURE = 0.0

# Some free models are reasoning models. Low effort keeps the reasoning budget
# small, so the model has tokens left for the tool call or the answer.
REASONING = {"effort": "low"}

TOP_K = 5
SNIPPET_CHARS = 350
MAX_READ_LINES = 60
CHUNK_CHARS = 800
