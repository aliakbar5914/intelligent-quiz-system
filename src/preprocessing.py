"""
Preprocessing module: text cleaning, feature engineering, encoding.
All functions are stateless except those that fit encoders (which save to disk).
"""

import re
import string
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder

_PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
MODEL_A_DIR   = _PROJECT_ROOT / "models" / "model_a" / "traditional"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_A_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer after cleaning."""
    return clean_text(text).split()


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_splits(raw_dir: str = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, val, test CSVs.
    Priority: data/processed/ (Kaggle pipeline) -> data/raw/ (legacy HuggingFace).
    Returns (train_df, val_df, test_df).
    """
    if raw_dir:
        data_dir = Path(raw_dir)
    else:
        processed = _PROJECT_ROOT / "data" / "processed"
        raw       = _PROJECT_ROOT / "data" / "raw"
        if (processed / "train.csv").exists() and (processed / "val.csv").exists():
            data_dir = processed
        else:
            data_dir = raw
    train_df = pd.read_csv(data_dir / "train.csv", encoding="utf-8")
    val_df   = pd.read_csv(data_dir / "val.csv", encoding="utf-8")
    test_df  = pd.read_csv(data_dir / "test.csv", encoding="utf-8")
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Row expansion: 1 RACE row -> 4 binary-labeled rows
# ---------------------------------------------------------------------------

def expand_to_binary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Each RACE row has 4 options. Expand to 4 rows each with:
      - combined_text: article + article + question + option (article doubled for weight)
      - option_text: the option text
      - option_label: A/B/C/D
      - label: 1 if this option is the correct answer, else 0
    y.mean() should be ~0.25 after expansion.
    """
    rows = []
    for _, row in df.iterrows():
        correct = str(row["answer"]).strip().upper()
        for opt in ["A", "B", "C", "D"]:
            option_text = str(row[opt])
            combined = (
                clean_text(row["article"]) + " " +
                clean_text(row["article"]) + " " +
                clean_text(row["question"]) + " " +
                clean_text(option_text)
            )
            rows.append({
                "id": row["id"],
                "article": clean_text(row["article"]),
                "question": clean_text(row["question"]),
                "option_text": clean_text(option_text),
                "option_label": opt,
                "combined_text": combined,
                "label": 1 if opt == correct else 0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TF-IDF vectorization (OPTIONAL - better performance)
# ---------------------------------------------------------------------------

def fit_tfidf(train_texts: list[str], save_path: str = None) -> TfidfVectorizer:
    """Fit TfidfVectorizer on training texts only. Saves to disk if save_path given."""
    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english",
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    vectorizer.fit(train_texts)
    if save_path:
        joblib.dump(vectorizer, save_path)
        print(f"TF-IDF vectorizer saved -> {save_path}")
    return vectorizer


def transform_tfidf(vectorizer: TfidfVectorizer, texts: list[str]):
    """Transform texts using already-fitted vectorizer (no refit - avoids data leakage)."""
    return vectorizer.transform(texts)


# ---------------------------------------------------------------------------
# Handcrafted lexical features
# ---------------------------------------------------------------------------

def jaccard_overlap(text_a: str, text_b: str) -> float:
    """Jaccard similarity between token sets of two texts."""
    set_a = set(tokenize(text_a))
    set_b = set(tokenize(text_b))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


WH_WORDS = {"what": 0, "who": 1, "where": 2, "when": 3, "why": 4, "how": 5, "which": 6}

def question_type(question: str) -> int:
    """Return integer encoding of question's Wh-word (7 = other/fill-in-blank)."""
    first = tokenize(question)[0] if tokenize(question) else ""
    return WH_WORDS.get(first, 7)


def answer_position(article: str, option: str) -> float:
    """Normalized position (0-1) of first occurrence of option tokens in article."""
    art_tokens = tokenize(article)
    opt_tokens = set(tokenize(option))
    for i, tok in enumerate(art_tokens):
        if tok in opt_tokens:
            return i / max(len(art_tokens), 1)
    return 1.0  # not found -> end of passage


def build_lexical_features(df: pd.DataFrame) -> np.ndarray:
    """
    Build handcrafted feature matrix from expanded dataframe.
    Returns shape (n_rows, 5).
    """
    features = []
    for _, row in df.iterrows():
        features.append([
            len(tokenize(row["option_text"])),                          # option length
            jaccard_overlap(row["article"], row["option_text"]),        # option-article overlap
            jaccard_overlap(row["question"], row["option_text"]),       # option-question overlap
            question_type(row["question"]),                             # Wh-word category
            answer_position(row["article"], row["option_text"]),        # position in article
        ])
    return np.array(features, dtype=np.float32)


# ---------------------------------------------------------------------------
# Cosine similarity features (requires fitted TF-IDF vectorizer)
# ---------------------------------------------------------------------------

def build_cosine_features(df: pd.DataFrame, vectorizer: TfidfVectorizer) -> np.ndarray:
    """
    Compute 3 cosine similarity scalars per row (vectorized - no per-row loop).
    Returns shape (n_rows, 3).
    """
    from sklearn.preprocessing import normalize

    art_vecs  = normalize(vectorizer.transform(df["article"].tolist()), norm="l2")
    q_vecs    = normalize(vectorizer.transform(df["question"].tolist()), norm="l2")
    opt_vecs  = normalize(vectorizer.transform(df["option_text"].tolist()), norm="l2")

    # Diagonal of A @ B.T gives pairwise dot products for matched rows
    cos_art_opt = np.asarray(art_vecs.multiply(opt_vecs).sum(axis=1)).flatten()
    cos_q_opt   = np.asarray(q_vecs.multiply(opt_vecs).sum(axis=1)).flatten()
    cos_art_q   = np.asarray(art_vecs.multiply(q_vecs).sum(axis=1)).flatten()

    return np.column_stack([cos_art_opt, cos_q_opt, cos_art_q]).astype(np.float32)


# ---------------------------------------------------------------------------
# One-Hot vocabulary (PRIMARY feature method per assignment spec)
# ---------------------------------------------------------------------------

def build_onehot_vocab(texts: list[str], max_vocab: int = 5000) -> dict[str, int]:
    """Build vocabulary from training texts (top max_vocab tokens by frequency)."""
    from collections import Counter
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {word: idx for idx, (word, _) in enumerate(counter.most_common(max_vocab))}
    return vocab


def onehot_encode(texts: list[str], vocab: dict[str, int]) -> np.ndarray:
    """Binary one-hot encode texts against vocab. Shape: (n_texts, vocab_size)."""
    matrix = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in tokenize(text):
            if tok in vocab:
                matrix[i, vocab[tok]] = 1.0
    return matrix


