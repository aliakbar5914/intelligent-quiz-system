"""
Model B training script.
Trains distractor ranker and hint scorer using improved features.
Run: python src/model_b_train.py
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from preprocessing import load_splits, fit_tfidf, clean_text, tokenize
from evaluate import evaluate_model_b_distractor
from model_b_features import (
    STOPWORDS, DISTRACTOR_FEATURE_COUNT, HINT_FEATURE_COUNT,
    extract_candidates_v2, is_valid_candidate, normalize_candidate,
    distractor_features_v2, hint_features_v2, hint_label,
)

RANDOM_STATE  = 42
_PROJECT_ROOT = Path(__file__).parent.parent
MODEL_B_DIR   = _PROJECT_ROOT / "models" / "model_b" / "traditional"
EVAL_DIR      = _PROJECT_ROOT / "outputs" / "evaluation"
MODEL_B_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Vectorizer
# ---------------------------------------------------------------------------

def prepare_vectorizer(train_df: pd.DataFrame):
    """Fit TF-IDF on article + question corpus for Model B."""
    print("Fitting Model B TF-IDF vectorizer...")
    texts = (
        train_df["article"].apply(clean_text).tolist() +
        train_df["question"].apply(clean_text).tolist()
    )
    vectorizer = fit_tfidf(texts, save_path=MODEL_B_DIR / "tfidf_vectorizer.pkl")
    return vectorizer


# ---------------------------------------------------------------------------
# Word2Vec
# ---------------------------------------------------------------------------

def train_word2vec(train_df: pd.DataFrame, vector_size: int = 100, sample_size: int = 10000):
    print("\n--- Word2Vec ---")
    try:
        from gensim.models import Word2Vec
    except ImportError:
        print("gensim not installed — skipping.")
        return None

    sentences = [tokenize(str(r["article"])) for _, r in train_df.head(sample_size).iterrows()]
    model = Word2Vec(
        sentences=sentences, vector_size=vector_size, window=5,
        min_count=2, workers=4, seed=RANDOM_STATE, epochs=5,
    )
    model.save(str(MODEL_B_DIR / "word2vec.model"))
    print(f"Word2Vec: vocab={len(model.wv)} words")
    return model


# ---------------------------------------------------------------------------
# Distractor ranker dataset
# ---------------------------------------------------------------------------

def build_distractor_dataset(df: pd.DataFrame, vectorizer, sample_size: int = 5000):
    """
    Positives: original RACE wrong options (human-authored, plausible).
    Negatives: correct answer, unrelated content words, low-quality candidates.
    """
    print("Building distractor ranker dataset...")
    X_rows, y_rows = [], []
    skipped = 0

    for _, row in df.head(sample_size).iterrows():
        correct  = str(row["answer"]).strip().upper()
        ans_text = str(row[correct])
        article  = str(row["article"])
        question = str(row["question"])

        # Positives: the 3 original wrong options
        for opt in ["A", "B", "C", "D"]:
            if opt == correct:
                continue
            opt_text = str(row[opt])
            if not is_valid_candidate(opt_text, ans_text):
                skipped += 1
                continue
            try:
                feat = distractor_features_v2(opt_text, ans_text, question, article, vectorizer)
                X_rows.append(feat); y_rows.append(1)
            except Exception:
                skipped += 1

        # Negatives: correct answer itself (hard negative)
        try:
            feat = distractor_features_v2(ans_text, ans_text, question, article, vectorizer)
            X_rows.append(feat); y_rows.append(0)
        except Exception:
            pass

        # Negatives: random article content words with low question relevance
        art_toks = [t for t in tokenize(clean_text(article)) if t not in STOPWORDS and len(t) > 3]
        q_toks   = set(tokenize(clean_text(question))) - STOPWORDS
        ans_toks = set(tokenize(clean_text(ans_text)))
        counter  = Counter(art_toks)
        neg_count = 0
        for tok, _ in counter.most_common(40):
            if neg_count >= 3:
                break
            if tok in q_toks or tok in ans_toks:
                continue
            if not is_valid_candidate(tok, ans_text):
                continue
            try:
                feat = distractor_features_v2(tok, ans_text, question, article, vectorizer)
                X_rows.append(feat); y_rows.append(0)
                neg_count += 1
            except Exception:
                pass

    y = np.array(y_rows)
    print(f"  Rows: {len(X_rows)}  pos={y.sum()}  neg={(~y.astype(bool)).sum()}  skipped={skipped}")
    return np.array(X_rows, dtype=np.float32), y


def train_distractor_ranker(X_tr, y_tr, X_vl=None, y_vl=None):
    print("\n--- Distractor Ranker (Logistic Regression) ---")
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    tr_acc = float((clf.predict(X_tr) == y_tr).mean())
    print(f"Train accuracy: {tr_acc:.3f}")
    print(classification_report(y_tr, clf.predict(X_tr), target_names=["neg","pos"], zero_division=0))
    if X_vl is not None and len(X_vl):
        vl_acc = float((clf.predict(X_vl) == y_vl).mean())
        print(f"Val accuracy:   {vl_acc:.3f}")
    joblib.dump(clf, MODEL_B_DIR / "distractor_ranker.pkl")
    return clf


# ---------------------------------------------------------------------------
# Hint scorer dataset
# ---------------------------------------------------------------------------

def build_hint_dataset(df: pd.DataFrame, vectorizer, sample_size: int = 3000):
    print("Building hint scorer dataset...")
    X_rows, y_rows = [], []
    for _, row in df.head(sample_size).iterrows():
        correct   = str(row["answer"]).strip().upper()
        ans_text  = str(row[correct])
        question  = str(row["question"])
        sentences = [s.strip() for s in str(row["article"]).split(".")
                     if 15 <= len(s.strip()) <= 400]
        for i, sent in enumerate(sentences):
            pos = i / max(len(sentences) - 1, 1)
            try:
                feat  = hint_features_v2(sent, question, ans_text, pos, vectorizer)
                label = hint_label(sent, question, ans_text, vectorizer)
                X_rows.append(feat); y_rows.append(label)
            except Exception:
                pass
    y = np.array(y_rows)
    print(f"  Rows: {len(X_rows)}  pos={y.sum()}  neg={(~y.astype(bool)).sum()}")
    return np.array(X_rows, dtype=np.float32), y


def train_hint_scorer(X_tr, y_tr):
    print("\n--- Hint Scorer (Logistic Regression) ---")
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    tr_acc = float((clf.predict(X_tr) == y_tr).mean())
    print(f"Train accuracy: {tr_acc:.3f}")
    print(classification_report(y_tr, clf.predict(X_tr), target_names=["neg","pos"], zero_division=0))
    joblib.dump(clf, MODEL_B_DIR / "hint_scorer.pkl")
    return clf


# ---------------------------------------------------------------------------
# Evaluation + artifacts
# ---------------------------------------------------------------------------

def evaluate_distractors_on_sample(df: pd.DataFrame, vectorizer, ranker, n: int = 100) -> dict:
    import time, sys
    sys.path.insert(0, str(Path(__file__).parent))
    from inference import generate_distractors, generate_hints

    print(f"\n--- Distractor + Hint Evaluation ({n} samples) ---")
    generated_all, reference_all = [], []
    latencies, valid_counts, unique_counts = [], [], []
    hint_p1, hint_p3 = [], []

    for _, row in df.head(n).iterrows():
        correct    = str(row["answer"]).strip().upper()
        ans_text   = str(row[correct])
        article    = str(row["article"])
        question   = str(row["question"])
        wrong_opts = [str(row[o]) for o in ["A","B","C","D"] if o != correct]

        t0 = time.time()
        distractors = generate_distractors(article, question, ans_text)
        latencies.append(time.time() - t0)

        generated_all.append(distractors)
        reference_all.append(wrong_opts)

        valid   = sum(1 for d in distractors if is_valid_candidate(d, ans_text))
        unique  = len(set(d.lower() for d in distractors))
        valid_counts.append(valid / max(len(distractors), 1))
        unique_counts.append(unique / max(len(distractors), 1))

        # Hint Precision@K
        hints = generate_hints(article, question, ans_text)
        ans_toks = set(tokenize(clean_text(ans_text)))
        def _hint_hit(h):
            return len(set(tokenize(clean_text(h))) & ans_toks) > 0 or clean_text(ans_text) in clean_text(h)
        hits = [_hint_hit(h) for h in hints]
        hint_p1.append(float(hits[0]) if hits else 0.0)
        hint_p3.append(float(any(hits)))

    from evaluate import evaluate_model_b_distractor
    prf = evaluate_model_b_distractor(generated_all, reference_all)

    # Top-3 hit rate
    hits_count = sum(
        1 for gen, ref in zip(generated_all, reference_all)
        if set(t for g in gen for t in g.lower().split() if len(t) > 3)
         & set(t for r in ref for t in r.lower().split() if len(t) > 3)
    )

    metrics = {
        **prf,
        "top3_hit_rate":    hits_count / max(n, 1),
        "validity_rate":    float(np.mean(valid_counts)),
        "uniqueness_rate":  float(np.mean(unique_counts)),
        "avg_latency_s":    float(np.mean(latencies)),
        "hint_precision_at_1": float(np.mean(hint_p1)),
        "hint_precision_at_3": float(np.mean(hint_p3)),
    }
    print(f"  {metrics}")
    return metrics


def save_model_b_samples(df: pd.DataFrame, n: int = 50):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from inference import generate_distractors, generate_hints

    rows = []
    for _, row in df.head(n).iterrows():
        correct    = str(row["answer"]).strip().upper()
        ans_text   = str(row[correct])
        article    = str(row["article"])
        question   = str(row["question"])
        wrong_opts = [str(row[o]) for o in ["A","B","C","D"] if o != correct]

        distractors = generate_distractors(article, question, ans_text)
        hints       = generate_hints(article, question, ans_text)
        valid_flags = [is_valid_candidate(d, ans_text) for d in distractors]

        rows.append({
            "article_id":             row.get("id", ""),
            "question":               question,
            "correct_answer":         ans_text,
            "generated_distractor_1": distractors[0] if len(distractors) > 0 else "",
            "generated_distractor_2": distractors[1] if len(distractors) > 1 else "",
            "generated_distractor_3": distractors[2] if len(distractors) > 2 else "",
            "reference_distractor_1": wrong_opts[0]  if len(wrong_opts) > 0  else "",
            "reference_distractor_2": wrong_opts[1]  if len(wrong_opts) > 1  else "",
            "reference_distractor_3": wrong_opts[2]  if len(wrong_opts) > 2  else "",
            "hint_1":                 hints[0] if len(hints) > 0 else "",
            "hint_2":                 hints[1] if len(hints) > 1 else "",
            "hint_3":                 hints[2] if len(hints) > 2 else "",
            "validity_flags":         str(valid_flags),
        })

    out = EVAL_DIR / "model_b_samples.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(f"Model B samples -> {out}  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_df, val_df, _ = load_splits()

    vectorizer = prepare_vectorizer(train_df)
    train_word2vec(train_df, sample_size=min(10000, len(train_df)))

    # Distractor ranker
    X_dist_tr, y_dist_tr = build_distractor_dataset(train_df, vectorizer, sample_size=5000)
    X_dist_vl, y_dist_vl = build_distractor_dataset(val_df,   vectorizer, sample_size=500)
    ranker = train_distractor_ranker(X_dist_tr, y_dist_tr, X_dist_vl, y_dist_vl)
    ranker_tr_acc = float((ranker.predict(X_dist_tr) == y_dist_tr).mean())

    # Hint scorer
    X_hint_tr, y_hint_tr = build_hint_dataset(train_df, vectorizer, sample_size=3000)
    X_hint_vl, y_hint_vl = build_hint_dataset(val_df,   vectorizer, sample_size=500)
    hint_clf = train_hint_scorer(X_hint_tr, y_hint_tr)
    hint_tr_acc = float((hint_clf.predict(X_hint_tr) == y_hint_tr).mean())
    hint_vl_acc = float((hint_clf.predict(X_hint_vl) == y_hint_vl).mean()) if len(X_hint_vl) else None

    # Evaluation
    dist_metrics = evaluate_distractors_on_sample(val_df, vectorizer, ranker, n=100)
    save_model_b_samples(val_df, n=50)

    eval_out = {
        "distractor": {"ranker_train_accuracy": ranker_tr_acc, **dist_metrics},
        "hint":       {"scorer_train_accuracy": hint_tr_acc, "scorer_val_accuracy": hint_vl_acc},
    }
    with open(EVAL_DIR / "model_b_metrics.json", "w") as f:
        json.dump(eval_out, f, indent=2, default=str)
    print(f"\nModel B metrics -> {EVAL_DIR / 'model_b_metrics.json'}")
    print("Model B training complete.")
