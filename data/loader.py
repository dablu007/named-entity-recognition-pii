"""
data/loader.py
==============
Loads NER training data from three possible sources:

  1. CoNLL-2003  — the industry-standard NER benchmark dataset, fetched from
                   HuggingFace Hub.  Contains ~14k training sentences annotated
                   with PER, ORG, LOC, MISC entities.  Requires internet access
                   on the first run; cached locally by the `datasets` library.

  2. CSV         — a CSV file with columns: sentence_id, word, ner_tag
                   One row per token.  Matches the format of sample_ner_data.csv.
                   Use this for custom / domain-specific training data.

  3. Parquet     — same schema as CSV, but in Apache Parquet binary format.
                   Preferred for large datasets (10k+ sentences) because Parquet
                   is columnar and loads ~10x faster than CSV.

Return format (same from all three sources)
-------------------------------------------
A dict with keys "train", "validation", "test", each containing a list of
sentences.  Each sentence is a list of (word, tag) tuples:

    [
        [("Barack", "B-PER"), ("Obama", "I-PER"), ("visited", "O"), ("London", "B-LOC")],
        [("Google", "B-ORG"), ("announced", "O"), ...],
        ...
    ]

This format feeds directly into training/features.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, List, Dict

import pandas as pd


# Type alias for readability
Sentence  = List[Tuple[str, str]]   # list of (word, BIO-tag) pairs
SentenceCorpus = List[Sentence]


# ---------------------------------------------------------------------------
# Public loader — picks the right backend based on data_source
# ---------------------------------------------------------------------------

def load_data(
    data_source: str = "csv",
    data_path: str | None = None,
) -> Dict[str, SentenceCorpus]:
    """
    Unified entry point for loading NER data.

    Parameters
    ----------
    data_source : "csv" | "parquet" | "conll2003"
    data_path   : path to the CSV or Parquet file.
                  Ignored when data_source="conll2003".
                  Defaults to the bundled sample_ner_data.csv.

    Returns
    -------
    dict with keys "train", "validation", "test" → list of sentences
    """
    if data_source == "conll2003":
        return _load_conll2003()

    # Resolve path — default to the bundled sample file
    path = Path(data_path) if data_path else Path(__file__).parent / "sample_ner_data.csv"

    if data_source == "csv":
        return _load_from_csv(path)
    elif data_source == "parquet":
        return _load_from_parquet(path)
    else:
        raise ValueError(f"Unknown data_source '{data_source}'. Use 'csv', 'parquet', or 'conll2003'.")


# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

def _load_from_csv(path: Path) -> Dict[str, SentenceCorpus]:
    """
    Loads a CSV file in token-per-row format:

        sentence_id | word    | ner_tag
        ------------|---------|--------
        0           | Barack  | B-PER
        0           | Obama   | I-PER
        0           | visited | O
        0           | London  | B-LOC

    Groups rows by sentence_id → builds list of (word, tag) tuples per sentence.
    Splits the corpus: 80% train, 10% validation, 10% test.

    Note: CSV is suitable for up to ~50k sentences.  For larger corpora,
    convert to Parquet with:  df.to_parquet("data.parquet", index=False)
    """
    df = pd.read_csv(path, dtype={"word": str, "ner_tag": str})
    _validate_csv_schema(df, path)

    sentences = _dataframe_to_sentences(df)
    return _split_corpus(sentences)


# ---------------------------------------------------------------------------
# Parquet loader
# ---------------------------------------------------------------------------

def _load_from_parquet(path: Path) -> Dict[str, SentenceCorpus]:
    """
    Loads a Parquet file with the same schema as the CSV (sentence_id, word, ner_tag).

    Why Parquet?
    Parquet is a columnar binary format.  For a 100k-sentence corpus,
    CSV read time is ~8s; Parquet is ~0.8s.  Also smaller on disk (~5x).

    pyarrow is required: `pip install pyarrow`
    """
    df = pd.read_parquet(path, columns=["sentence_id", "word", "ner_tag"])
    _validate_csv_schema(df, path)

    sentences = _dataframe_to_sentences(df)
    return _split_corpus(sentences)


# ---------------------------------------------------------------------------
# CoNLL-2003 loader (HuggingFace Hub)
# ---------------------------------------------------------------------------

def _load_conll2003() -> Dict[str, SentenceCorpus]:
    """
    Downloads (and caches) the CoNLL-2003 NER dataset from HuggingFace Hub.

    What is CoNLL-2003?
    -------------------
    The Conference on Natural Language Learning 2003 shared task dataset.
    It is the de-facto benchmark for English NER.  Contains Reuters news
    wire articles (~300k tokens) annotated with 4 entity types:

        PER  — person names          (e.g. "Barack Obama")
        ORG  — organisations         (e.g. "Google", "United Nations")
        LOC  — locations             (e.g. "London", "New York")
        MISC — miscellaneous entities (e.g. "iPhone", "Olympics")

    Tags follow BIO2 format:
        B-PER = beginning of a PER entity
        I-PER = inside a PER entity (continuation)
        O     = not an entity

    Splits:
        train      : 14,041 sentences
        validation :  3,250 sentences
        test       :  3,684 sentences

    First call downloads ~4MB and caches at ~/.cache/huggingface/datasets/
    Subsequent calls load from the cache (no internet needed).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "Install the HuggingFace datasets library: pip install datasets"
        )

    print("[DataLoader] Fetching CoNLL-2003 from HuggingFace Hub (cached after first run)...")
    raw = load_dataset("conll2003", trust_remote_code=True)

    # The dataset stores NER tags as integers.  We need the string names.
    # features["ner_tags"].feature.names gives the mapping: [O, B-PER, I-PER, ...]
    label_names = raw["train"].features["ner_tags"].feature.names

    def convert(split_name: str) -> SentenceCorpus:
        sentences = []
        for example in raw[split_name]:
            tokens = example["tokens"]
            tags   = [label_names[t] for t in example["ner_tags"]]
            sentences.append(list(zip(tokens, tags)))
        return sentences

    corpus = {
        "train":      convert("train"),
        "validation": convert("validation"),
        "test":       convert("test"),
    }
    print(
        f"[DataLoader] CoNLL-2003 loaded — "
        f"train={len(corpus['train'])} | "
        f"val={len(corpus['validation'])} | "
        f"test={len(corpus['test'])} sentences"
    )
    return corpus


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_csv_schema(df: pd.DataFrame, path: Path) -> None:
    """Raises a clear error if required columns are missing."""
    required = {"sentence_id", "word", "ner_tag"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"File '{path}' is missing columns: {missing}. "
            f"Expected: sentence_id, word, ner_tag. Got: {list(df.columns)}"
        )


def _dataframe_to_sentences(df: pd.DataFrame) -> SentenceCorpus:
    """
    Groups a token-per-row DataFrame into a list of sentences.

    groupby("sentence_id") creates one group per sentence, preserving
    row order within each group (important — tokens must stay in order).
    """
    sentences = []
    for _, group in df.groupby("sentence_id", sort=True):
        sentence = list(zip(group["word"].tolist(), group["ner_tag"].tolist()))
        sentences.append(sentence)
    return sentences


def _split_corpus(
    sentences: SentenceCorpus,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Dict[str, SentenceCorpus]:
    """
    Splits a flat list of sentences into train / validation / test sets.

    Uses a deterministic 80/10/10 split (no random shuffling) so the split
    is stable across runs.  Shuffling would change the split every run and
    make evaluation results non-reproducible.

    For small datasets (< 200 sentences), we still maintain the split so
    the API is consistent, even though test/val sets may be tiny.
    """
    n       = len(sentences)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train = sentences[:n_train]
    val   = sentences[n_train : n_train + n_val]
    test  = sentences[n_train + n_val :]

    print(
        f"[DataLoader] Split — "
        f"train={len(train)} | val={len(val)} | test={len(test)} sentences"
    )
    return {"train": train, "validation": val, "test": test}
