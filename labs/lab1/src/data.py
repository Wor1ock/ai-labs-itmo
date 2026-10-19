import numpy as np
from datasets import load_dataset

DATASET = "fancyzhx/ag_news"


def load_ag_news(n_train=10000, n_test=3000, seed=42):
    """Load ag_news and take a stratified subset of the train and test splits."""
    ds = load_dataset(DATASET)
    out = {}
    for name, n in [("train", n_train), ("test", n_test)]:
        df = ds[name].to_pandas()
        # same share of every class in the subset
        df = df.groupby("label", group_keys=False).sample(n=n // df["label"].nunique(), random_state=seed)
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        out[name] = df
    names = ds["train"].features["label"].names
    return out["train"], out["test"], names


def check_df(df):
    """Print shape, dtypes, missing values, duplicates, value ranges."""
    print("shape:", df.shape)
    print("dtypes:", df.dtypes.to_dict())
    print("missing:", df.isna().sum().to_dict())
    print("duplicate texts:", df["text"].duplicated().sum())
    print("label counts:", df["label"].value_counts().sort_index().to_dict())
    lens = df["text"].str.split().str.len()
    print("words per text (min/median/max):", lens.min(), int(lens.median()), lens.max())
