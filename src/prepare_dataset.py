"""
Dataset preparation: load Kaggle RACE CSV, validate, clean, split 80/10/10.
Run: python src/prepare_dataset.py --input data/raw/race_dataset.csv

The Kaggle RACE dataset (ankitdhiman7/race-dataset) is a single CSV file.
This script normalises column names, splits, and saves to data/processed/.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Column name normalisation — handles multiple Kaggle RACE formats
# ---------------------------------------------------------------------------

COLUMN_ALIASES = {
    "article":  ["article", "passage", "context", "text"],
    "question": ["question", "query"],
    "A":        ["A", "option_a", "option_1", "a", "choice_a"],
    "B":        ["B", "option_b", "option_2", "b", "choice_b"],
    "C":        ["C", "option_c", "option_3", "c", "choice_c"],
    "D":        ["D", "option_d", "option_4", "d", "choice_d"],
    "answer":   ["answer", "correct", "correct_answer", "label", "ans"],
}


def _find_col(df: pd.DataFrame, aliases: list[str]) -> str | None:
    for a in aliases:
        if a in df.columns:
            return a
        # case-insensitive
        matches = [c for c in df.columns if c.lower() == a.lower()]
        if matches:
            return matches[0]
    return None


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename Kaggle columns to standard: id, article, question, A, B, C, D, answer."""
    rename = {}
    missing = []
    for target, aliases in COLUMN_ALIASES.items():
        found = _find_col(df, aliases)
        if found is None:
            missing.append(target)
        elif found != target:
            rename[found] = target

    if missing:
        # Try to handle 'options' as a list column
        if "options" in df.columns or "choices" in df.columns:
            opt_col = "options" if "options" in df.columns else "choices"
            print(f"Expanding list column '{opt_col}' into A/B/C/D...")
            df[["A", "B", "C", "D"]] = pd.DataFrame(
                df[opt_col].apply(
                    lambda x: (x if isinstance(x, list) else eval(str(x)))[:4]
                ).tolist(),
                index=df.index,
            )
            missing = [m for m in missing if m not in ("A", "B", "C", "D")]

    if missing:
        raise ValueError(
            f"Could not find required columns: {missing}\n"
            f"Available columns: {list(df.columns)}\n"
            "Please check the Kaggle CSV format and update COLUMN_ALIASES in prepare_dataset.py."
        )

    if rename:
        df = df.rename(columns=rename)
        print(f"Renamed columns: {rename}")

    # Ensure id column
    if "id" not in df.columns:
        df.insert(0, "id", range(len(df)))

    return df[["id", "article", "question", "A", "B", "C", "D", "answer"]]


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop bad rows, normalise answer labels."""
    original_len = len(df)

    # Normalise answer to uppercase A/B/C/D
    df["answer"] = df["answer"].astype(str).str.strip().str.upper()

    # Keep only valid answers
    valid = df["answer"].isin(["A", "B", "C", "D"])
    df = df[valid].copy()

    # Drop rows with empty article or question
    df = df[df["article"].astype(str).str.strip().ne("")]
    df = df[df["question"].astype(str).str.strip().ne("")]

    # Drop rows with any missing option
    for opt in ["A", "B", "C", "D"]:
        df = df[df[opt].astype(str).str.strip().ne("nan")]
        df = df[df[opt].astype(str).str.strip().ne("")]

    df = df.reset_index(drop=True)
    print(f"Cleaning: {original_len} rows → {len(df)} rows ({original_len - len(df)} dropped)")
    return df


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """80% train / 10% val / 10% test, stratified by answer column."""
    print(f"\nSplitting {len(df)} rows → 80/10/10 (stratified by answer)...")

    try:
        train_df, temp_df = train_test_split(
            df, test_size=0.20, random_state=RANDOM_STATE, stratify=df["answer"]
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=RANDOM_STATE, stratify=temp_df["answer"]
        )
    except ValueError:
        # Fallback: no stratification if a class is too rare
        print("Warning: stratification failed, splitting without stratification.")
        train_df, temp_df = train_test_split(df, test_size=0.20, random_state=RANDOM_STATE)
        val_df, test_df   = train_test_split(temp_df, test_size=0.50, random_state=RANDOM_STATE)

    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_distribution(df: pd.DataFrame, name: str):
    dist = df["answer"].value_counts().sort_index()
    pct  = (dist / len(df) * 100).round(1)
    print(f"\n{name} answer distribution:")
    for label in ["A", "B", "C", "D"]:
        count = dist.get(label, 0)
        p     = pct.get(label, 0.0)
        print(f"  {label}: {count:>5,}  ({p:.1f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def prepare(input_path: Path):
    print(f"Loading Kaggle RACE dataset from: {input_path}")
    if not input_path.exists():
        print(
            f"\nERROR: File not found: {input_path}\n"
            "Download the RACE dataset from:\n"
            "  https://www.kaggle.com/datasets/ankitdhiman7/race-dataset\n"
            f"and place the CSV file at: {input_path}"
        )
        sys.exit(1)

    df = pd.read_csv(input_path)
    print(f"Loaded {len(df):,} rows, columns: {list(df.columns)}")

    df = normalise_columns(df)
    df = clean_dataset(df)

    log_distribution(df, "Full dataset")

    train_df, val_df, test_df = split_dataset(df)

    log_distribution(train_df, "Train")
    log_distribution(val_df,   "Val")
    log_distribution(test_df,  "Test")

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR   / "val.csv",   index=False)
    test_df.to_csv(PROCESSED_DIR  / "test.csv",  index=False)

    print(f"\nSaved splits to {PROCESSED_DIR}/")
    print("  train.csv  val.csv  test.csv")
    return train_df, val_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Kaggle RACE dataset")
    parser.add_argument(
        "--input", type=Path,
        default=_PROJECT_ROOT / "data" / "raw" / "race_dataset.csv",
        help="Path to the raw Kaggle RACE CSV file",
    )
    args = parser.parse_args()
    prepare(args.input)
