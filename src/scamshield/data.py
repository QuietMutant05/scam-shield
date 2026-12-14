"""Load the SMS Spam Collection (Almeida & Gomez Hidalgo, 2011).

5,574 real English SMS messages labelled ham or spam. The UCI page is the
official home; we download a byte-identical public mirror of the TSV.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

MIRROR_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


def load_sms(path: str | Path = "data/raw/sms.tsv", download: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIRROR_URL, path)
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"], quoting=3, dtype=str)
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate messages.

    About 7% of the corpus is repeated texts (mostly identical spam blasts).
    If copies land on both sides of a split the test score is inflated, so
    every experiment de-duplicates first.
    """
    key = df["text"].str.strip().str.lower()
    return df.loc[~key.duplicated()].reset_index(drop=True)


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    tr, te = train_test_split(df, test_size=test_size, stratify=df["y"], random_state=seed)
    return tr.reset_index(drop=True), te.reset_index(drop=True)
