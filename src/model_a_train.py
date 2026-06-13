"""
Model A training script.
Trains LR, SVM, NB classifiers + unsupervised (K-Means, Label Propagation) + ensemble.
Run: python src/model_a_train.py
"""


import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack, csr_matrix
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.semi_supervised import LabelPropagation
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from preprocessing import (
    load_splits, expand_to_binary, fit_tfidf, transform_tfidf,
    build_lexical_features, build_cosine_features,
)
from evaluate import evaluate_model_a, evaluate_clustering, clustering_purity

RANDOM_STATE  = 42
_PROJECT_ROOT = Path(__file__).parent.parent
MODEL_A_DIR   = _PROJECT_ROOT / "models" / "model_a" / "traditional"
MODEL_A_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Step 1 - Load and expand data
# ---------------------------------------------------------------------------

def prepare_data(sample_size: int = None):
    """Load splits, expand to binary rows, build feature matrices."""
    print("Loading data...")
    train_df, val_df, _ = load_splits()

    if sample_size:
        train_df = train_df.sample(sample_size, random_state=RANDOM_STATE)

    print(f"Expanding rows: {len(train_df)} train rows -> {len(train_df)*4} binary rows")
    train_exp = expand_to_binary(train_df)
    val_exp   = expand_to_binary(val_df)

    y_train = train_exp["label"].values
    y_val   = val_exp["label"].values
    print(f"Label balance - train: {y_train.mean():.3f}  val: {y_val.mean():.3f}")

    # Fit TF-IDF on combined training texts
    print("Fitting TF-IDF vectorizer...")
    vectorizer = fit_tfidf(
        train_exp["combined_text"].tolist(),
        save_path=MODEL_A_DIR / "tfidf_vectorizer.pkl",
    )

    X_train_tfidf = transform_tfidf(vectorizer, train_exp["combined_text"].tolist())
    X_val_tfidf   = transform_tfidf(vectorizer, val_exp["combined_text"].tolist())

    # Cosine similarity features (dense)
    print("Building cosine similarity features...")
    cos_train = build_cosine_features(train_exp, vectorizer)
    cos_val   = build_cosine_features(val_exp, vectorizer)

    # Lexical features (dense)
    print("Building lexical features...")
    lex_train = build_lexical_features(train_exp)
    lex_val   = build_lexical_features(val_exp)

    # Combined: TF-IDF (sparse) + cosine + lexical (dense converted to sparse)
    X_train = hstack([X_train_tfidf, csr_matrix(cos_train), csr_matrix(lex_train)])
    X_val   = hstack([X_val_tfidf,   csr_matrix(cos_val),   csr_matrix(lex_val)])

    return X_train, X_val, y_train, y_val, vectorizer, train_exp, val_exp


# ---------------------------------------------------------------------------
# Step 2 - Traditional ML models
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train, y_train, X_val, y_val):
    """Train LR with grid search. Returns best model and val metrics."""
    print("\n--- Logistic Regression ---")
    param_grid = {"C": [0.1, 1.0, 10.0]}
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    gs = GridSearchCV(lr, param_grid, cv=3, scoring="f1_macro", n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    print(f"Best params: {gs.best_params_}")
    y_pred = best.predict(X_val)
    y_prob = best.predict_proba(X_val)
    metrics = evaluate_model_a(y_val, y_pred, y_prob)
    print(f"Val metrics: {metrics}")
    joblib.dump(best, MODEL_A_DIR / "logistic_regression.pkl")
    return best, metrics


def train_svm(X_train, y_train, X_val, y_val):
    """Train SGDClassifier with hinge loss (linear SVM) - fast, balanced."""
    print("\n--- Support Vector Machine (SGD/Linear SVM) ---")
    # modified_huber gives smooth probabilities without a separate calibration step
    svm = SGDClassifier(
        loss="modified_huber",
        class_weight="balanced",
        max_iter=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_val)
    y_prob = svm.predict_proba(X_val)
    metrics = evaluate_model_a(y_val, y_pred, y_prob)
    print(f"Val metrics: {metrics}")
    joblib.dump(svm, MODEL_A_DIR / "svm_classifier.pkl")
    return svm, metrics


def train_naive_bayes(train_exp: pd.DataFrame, val_exp: pd.DataFrame, vectorizer):
    """Train NB on question tokens for question-type classification."""
    print("\n--- Naive Bayes (question type classifier) ---")
    from preprocessing import question_type
    from sklearn.feature_extraction.text import TfidfVectorizer as TV

    q_vectorizer = TV(max_features=5000, stop_words="english")
    X_q_train = q_vectorizer.fit_transform(train_exp["question"].tolist())
    X_q_val   = q_vectorizer.transform(val_exp["question"].tolist())

    y_q_train = train_exp["question"].apply(question_type).values
    y_q_val   = val_exp["question"].apply(question_type).values

    nb = MultinomialNB()
    nb.fit(X_q_train, y_q_train)
    acc = (nb.predict(X_q_val) == y_q_val).mean()
    print(f"NB question-type accuracy: {acc:.3f}")
    joblib.dump(nb, MODEL_A_DIR / "naive_bayes_qtype.pkl")
    joblib.dump(q_vectorizer, MODEL_A_DIR / "nb_vectorizer.pkl")
    return nb


# ---------------------------------------------------------------------------
# Step 3 - Unsupervised / Semi-Supervised
# ---------------------------------------------------------------------------

def train_kmeans(X_train, y_train, k_values=(4, 8, 16)):
    """K-Means clustering on TF-IDF feature space."""
    print("\n--- K-Means Clustering ---")
    results = {}
    from sklearn.decomposition import TruncatedSVD

    # Reduce dims for speed (TF-IDF is sparse, use TruncatedSVD not PCA)
    svd = TruncatedSVD(n_components=100, random_state=RANDOM_STATE)
    X_reduced = svd.fit_transform(X_train)

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_reduced)
        metrics = evaluate_clustering(X_reduced, labels)
        purity  = clustering_purity(y_train, labels)
        metrics["purity"] = purity
        print(f"  k={k}: {metrics}")
        results[k] = metrics
        joblib.dump(km, MODEL_A_DIR / f"kmeans_k{k}.pkl")

    joblib.dump(svd, MODEL_A_DIR / "svd_reducer.pkl")
    return results


def train_label_propagation(X_train, y_train, labeled_size: int = 1000):
    """Label Propagation using small labeled set + large unlabeled set."""
    print(f"\n--- Label Propagation (labeled={labeled_size}) ---")
    from sklearn.decomposition import TruncatedSVD

    svd       = joblib.load(MODEL_A_DIR / "svd_reducer.pkl")
    X_reduced = svd.transform(X_train)

    # Mark all beyond labeled_size as unlabeled (-1)
    y_semi = y_train.copy().astype(int)
    y_semi[labeled_size:] = -1

    lp = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=1000)
    lp.fit(X_reduced, y_semi)

    y_pred  = lp.predict(X_reduced[:labeled_size])
    metrics = evaluate_model_a(y_train[:labeled_size], y_pred)
    print(f"Label Propagation metrics (labeled portion): {metrics}")
    joblib.dump(lp, MODEL_A_DIR / "label_propagation.pkl")
    return lp, metrics


# ---------------------------------------------------------------------------
# Step 4 - Ensemble
# ---------------------------------------------------------------------------

def train_ensemble(lr, svm, X_train, y_train, X_val, y_val):
    """Soft-voting ensemble: average probabilities from LR and calibrated SVM."""
    print("\n--- Ensemble (Soft Voting: LR + SVM) ---")
    y_prob_lr  = lr.predict_proba(X_val)
    y_prob_svm = svm.predict_proba(X_val)
    y_prob_avg = (y_prob_lr + y_prob_svm) / 2
    y_pred     = (y_prob_avg[:, 1] >= 0.5).astype(int)
    metrics    = evaluate_model_a(y_val, y_pred, y_prob_avg)
    print(f"Ensemble val metrics: {metrics}")

    # Save both models together as a simple dict for inference
    ensemble_bundle = {"lr": lr, "svm": svm}
    joblib.dump(ensemble_bundle, MODEL_A_DIR / "ensemble.pkl")
    # Best single classifier for inference.py (use LR - faster at inference)
    joblib.dump(lr, MODEL_A_DIR / "best_classifier.pkl")
    return ensemble_bundle, metrics


# ---------------------------------------------------------------------------
# One-Hot Encoding model (PRIMARY feature method per spec)
# ---------------------------------------------------------------------------

def train_onehot_logistic_regression(train_exp: pd.DataFrame, val_exp: pd.DataFrame):
    """
    Train Logistic Regression using One-Hot Encoding as PRIMARY feature method.
    Required by assignment spec (TF-IDF is optional/secondary).
    """
    print("\n--- Logistic Regression (One-Hot Encoding - PRIMARY) ---")
    from preprocessing import build_onehot_vocab, onehot_encode

    vocab      = build_onehot_vocab(train_exp["combined_text"].tolist(), max_vocab=5000)
    X_oh_train = onehot_encode(train_exp["combined_text"].tolist(), vocab)
    X_oh_val   = onehot_encode(val_exp["combined_text"].tolist(), vocab)
    y_train    = train_exp["label"].values
    y_val      = val_exp["label"].values

    lr_oh = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    lr_oh.fit(X_oh_train, y_train)
    y_pred  = lr_oh.predict(X_oh_val)
    y_prob  = lr_oh.predict_proba(X_oh_val)
    metrics = evaluate_model_a(y_val, y_pred, y_prob)
    print(f"One-Hot LR Val: Acc={metrics['accuracy']:.4f}  F1={metrics['macro_f1']:.4f}")
    joblib.dump(lr_oh, MODEL_A_DIR / "onehot_lr.pkl")
    joblib.dump(vocab, MODEL_A_DIR / "onehot_vocab.pkl")
    return lr_oh, vocab, metrics


# ---------------------------------------------------------------------------
# Template-based Question Generator
# ---------------------------------------------------------------------------

WH_TEMPLATES = {
    "who":   ("Who", ["person", "people", "man", "woman", "he", "she", "they", "name"]),
    "what":  ("What", []),
    "where": ("Where", ["place", "location", "city", "country", "room", "school", "home"]),
    "when":  ("When", ["year", "day", "time", "month", "century", "after", "before"]),
    "why":   ("Why", ["because", "reason", "cause", "purpose"]),
    "how":   ("How", ["way", "method", "process", "number", "much", "many"]),
}


def generate_question(article: str, correct_answer: str) -> str:
    """
    Template-based question generator.
    Step 1: Extract best candidate sentence by keyword overlap with correct answer.
    Step 2: Select Wh-word template by matching answer tokens to template hints.
    Step 3: Return question string.
    """
    from preprocessing import tokenize, clean_text

    sentences  = [s.strip() for s in article.split(".") if len(s.strip()) > 15]
    ans_tokens = set(tokenize(clean_text(correct_answer)))

    # Score each sentence by overlap with answer tokens
    scored = []
    for sent in sentences:
        s_tokens = set(tokenize(clean_text(sent)))
        overlap  = len(s_tokens & ans_tokens) / max(len(ans_tokens), 1)
        scored.append((sent, overlap))
    scored.sort(key=lambda x: x[1], reverse=True)
    best_sent = scored[0][0] if scored else article[:100]

    # Choose Wh-word by matching answer tokens to template hint words
    chosen_wh = "What"
    for wh, (wh_word, hints) in WH_TEMPLATES.items():
        if any(h in ans_tokens for h in hints):
            chosen_wh = wh_word
            break

    # Build question: "Wh-word [verb phrase from sentence]?"
    words = best_sent.split()
    stub  = " ".join(words[:8]) if len(words) > 8 else best_sent
    return f"{chosen_wh} does the passage say about {stub.lower().rstrip('.,;')}?"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Use sample_size=10000 for fast iteration; set None for full training
    X_train, X_val, y_train, y_val, vectorizer, train_exp, val_exp = prepare_data(sample_size=10000)

    lr,  lr_metrics  = train_logistic_regression(X_train, y_train, X_val, y_val)
    svm, svm_metrics = train_svm(X_train, y_train, X_val, y_val)
    nb               = train_naive_bayes(train_exp, val_exp, vectorizer)
    km_results       = train_kmeans(X_train, y_train)
    lp, lp_metrics   = train_label_propagation(X_train, y_train)
    ens, ens_metrics = train_ensemble(lr, svm, X_train, y_train, X_val, y_val)
    lr_oh, oh_vocab, oh_metrics = train_onehot_logistic_regression(train_exp, val_exp)

    # Question-level accuracy (diagnostic)
    print("\n--- Question-Level Accuracy (diagnostic) ---")
    from evaluate import question_level_accuracy, save_eval_json
    ql = question_level_accuracy(val_exp, lr, vectorizer)
    print(f"Question-level accuracy (LR): {ql['question_level_accuracy']:.4f}  ({ql['n_questions']} questions)")

    # Save question-level predictions CSV
    EVAL_DIR = _PROJECT_ROOT / "outputs" / "evaluation"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ql["predictions_df"].to_csv(EVAL_DIR / "model_a_predictions.csv", index=False)

    # Save consolidated eval JSON
    eval_summary = {
        "option_level": {
            "LR_TF-IDF":        lr_metrics,
            "SVM_TF-IDF":       svm_metrics,
            "LR_OneHot":        oh_metrics,
            "LabelPropagation": lp_metrics,
            "Ensemble":         ens_metrics,
        },
        "clustering": {str(k): v for k, v in km_results.items()},
        "question_level_accuracy_LR": ql["question_level_accuracy"],
        "n_val_questions":            ql["n_questions"],
    }
    save_eval_json(eval_summary, EVAL_DIR / "model_a_metrics.json")

    print("\n=== Final Comparison Table ===")
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10}")
    print("-" * 47)
    for name, m in [("LR (TF-IDF)", lr_metrics), ("SVM (TF-IDF)", svm_metrics),
                    ("LR (One-Hot)", oh_metrics), ("Label Propagation", lp_metrics),
                    ("Ensemble", ens_metrics)]:
        print(f"{name:<25} {m['accuracy']:>10.4f} {m['macro_f1']:>10.4f}")
    print(f"\nQuestion-level accuracy (LR): {ql['question_level_accuracy']:.4f}")
    print(f"Evaluation saved -> {EVAL_DIR}")


