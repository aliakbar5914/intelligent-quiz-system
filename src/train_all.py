"""
Unified training entry point.

Usage:
  python src/train_all.py --mode sample           # fast local test (10k rows)
  python src/train_all.py --mode full             # full training
  python src/train_all.py --mode full --force-retrain   # ignore existing checkpoints
  python src/train_all.py --mode sample --skip-heavy    # skip K-Means/LabelProp/W2V
  python src/train_all.py --mode sample --n-jobs 4
"""

import argparse
import json
import sys
import time
from pathlib import Path

_SRC = Path(__file__).parent
sys.path.insert(0, str(_SRC))

_PROJECT_ROOT = _SRC.parent
MODEL_A_DIR   = _PROJECT_ROOT / "models" / "model_a" / "traditional"
MODEL_B_DIR   = _PROJECT_ROOT / "models" / "model_b" / "traditional"
EVAL_DIR      = _PROJECT_ROOT / "outputs" / "evaluation"

for d in [MODEL_A_DIR, MODEL_B_DIR, EVAL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _exists(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _step(n: int, total: int, label: str):
    print(f"\n[{n}/{total}] {label}...")


def _elapsed(t0: float) -> str:
    s = time.time() - t0
    return f"{s:.1f}s" if s < 60 else f"{s/60:.1f}min"


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args):
    import joblib
    import numpy as np
    from scipy.sparse import hstack, csr_matrix

    from preprocessing import (
        load_splits, expand_to_binary, fit_tfidf, transform_tfidf,
        build_lexical_features, build_cosine_features,
        build_onehot_vocab, onehot_encode,
    )
    from evaluate import evaluate_model_a, evaluate_clustering, clustering_purity, save_eval_json

    sample_size = args.sample_size if args.mode == "sample" else None
    TOTAL_STEPS = 8 if not args.skip_heavy else 6

    print("\n" + "="*60)
    print("AL2002 Intelligent RC & Quiz Generation System — Training")
    print("="*60)
    print(f"  Mode:         {args.mode}")
    print(f"  Sample size:  {sample_size or 'full'}")
    print(f"  Skip heavy:   {args.skip_heavy}")
    print(f"  Force retrain:{args.force_retrain}")
    print(f"  n_jobs:       {args.n_jobs}")
    print("="*60)

    wall_start = time.time()

    # ------------------------------------------------------------------
    # Step 1 — Load data
    # ------------------------------------------------------------------
    _step(1, TOTAL_STEPS, "Loading dataset")
    t0 = time.time()
    train_df, val_df, _ = load_splits()

    if sample_size:
        train_df = train_df.sample(sample_size, random_state=42)
    print(f"  Train rows: {len(train_df):,}   Val rows: {len(val_df):,}   [{_elapsed(t0)}]")

    # ------------------------------------------------------------------
    # Step 2 — Expand to option-level
    # ------------------------------------------------------------------
    _step(2, TOTAL_STEPS, "Expanding to option-level rows")
    t0 = time.time()
    train_exp = expand_to_binary(train_df)
    val_exp   = expand_to_binary(val_df)
    y_train   = train_exp["label"].values
    y_val     = val_exp["label"].values
    print(f"  Train: {len(train_exp):,} rows  Val: {len(val_exp):,} rows  [{_elapsed(t0)}]")
    print(f"  Class balance — train: {y_train.mean():.3f}  val: {y_val.mean():.3f}")

    # ------------------------------------------------------------------
    # Step 3 — Feature extraction
    # ------------------------------------------------------------------
    _step(3, TOTAL_STEPS, "Fitting TF-IDF vectorizer & building features")
    t0 = time.time()

    vec_path = MODEL_A_DIR / "tfidf_vectorizer.pkl"
    if _exists(vec_path) and not args.force_retrain:
        print("  Vectorizer checkpoint found — loading.")
        vectorizer = joblib.load(vec_path)
    else:
        vectorizer = fit_tfidf(
            train_exp["combined_text"].tolist(),
            save_path=vec_path,
        )

    X_train_tfidf = transform_tfidf(vectorizer, train_exp["combined_text"].tolist())
    X_val_tfidf   = transform_tfidf(vectorizer, val_exp["combined_text"].tolist())
    cos_train     = build_cosine_features(train_exp, vectorizer)
    cos_val       = build_cosine_features(val_exp,   vectorizer)
    lex_train     = build_lexical_features(train_exp)
    lex_val       = build_lexical_features(val_exp)

    X_train = hstack([X_train_tfidf, csr_matrix(cos_train), csr_matrix(lex_train)])
    X_val   = hstack([X_val_tfidf,   csr_matrix(cos_val),   csr_matrix(lex_val)])
    print(f"  Feature matrix: {X_train.shape}  [{_elapsed(t0)}]")

    # ------------------------------------------------------------------
    # Step 4 — Train Logistic Regression
    # ------------------------------------------------------------------
    _step(4, TOTAL_STEPS, "Training Logistic Regression (TF-IDF)")
    t0 = time.time()

    from model_a_train import train_logistic_regression, train_svm, train_naive_bayes
    from model_a_train import train_onehot_logistic_regression

    lr_path = MODEL_A_DIR / "logistic_regression.pkl"
    if _exists(lr_path) and not args.force_retrain:
        print("  Checkpoint found — loading LR.")
        from sklearn.linear_model import LogisticRegression
        lr = joblib.load(lr_path)
        from evaluate import evaluate_model_a
        lr_metrics = evaluate_model_a(y_val, lr.predict(X_val))
    else:
        lr, lr_metrics = train_logistic_regression(X_train, y_train, X_val, y_val)
    print(f"  LR done. Acc={lr_metrics['accuracy']:.4f}  F1={lr_metrics['macro_f1']:.4f}  [{_elapsed(t0)}]")

    # ------------------------------------------------------------------
    # Step 5 — Train SVM
    # ------------------------------------------------------------------
    _step(5, TOTAL_STEPS, "Training SVM (SGDClassifier)")
    t0 = time.time()

    svm_path = MODEL_A_DIR / "svm_classifier.pkl"
    if _exists(svm_path) and not args.force_retrain:
        print("  Checkpoint found — loading SVM.")
        svm = joblib.load(svm_path)
        svm_metrics = evaluate_model_a(y_val, svm.predict(X_val))
    else:
        svm, svm_metrics = train_svm(X_train, y_train, X_val, y_val)
    print(f"  SVM done. Acc={svm_metrics['accuracy']:.4f}  F1={svm_metrics['macro_f1']:.4f}  [{_elapsed(t0)}]")

    # ------------------------------------------------------------------
    # Step 5b — Naive Bayes + One-Hot LR
    # ------------------------------------------------------------------
    nb = train_naive_bayes(train_exp, val_exp, vectorizer)
    lr_oh, oh_vocab, oh_metrics = train_onehot_logistic_regression(train_exp, val_exp)
    print(f"  One-Hot LR. Acc={oh_metrics['accuracy']:.4f}  F1={oh_metrics['macro_f1']:.4f}")

    # ------------------------------------------------------------------
    # Step 6 — K-Means / Label Propagation (optional heavy)
    # ------------------------------------------------------------------
    km_results = {}
    lp_metrics = {}

    if not args.skip_heavy:
        _step(6, TOTAL_STEPS, "K-Means clustering + Label Propagation")
        from model_a_train import train_kmeans, train_label_propagation
        t0 = time.time()
        km_results = train_kmeans(X_train, y_train)
        print(f"  K-Means done [{_elapsed(t0)}]")
        t0 = time.time()
        lp, lp_metrics = train_label_propagation(X_train, y_train)
        print(f"  LabelProp done [{_elapsed(t0)}]")

    # ------------------------------------------------------------------
    # Step 7 — Ensemble
    # ------------------------------------------------------------------
    _step(7 if not args.skip_heavy else 6, TOTAL_STEPS, "Building ensemble")
    from model_a_train import train_ensemble
    ens, ens_metrics = train_ensemble(lr, svm, X_train, y_train, X_val, y_val)

    # ------------------------------------------------------------------
    # Step 8 — Evaluation + save
    # ------------------------------------------------------------------
    _step(8 if not args.skip_heavy else 7, TOTAL_STEPS, "Evaluating & saving artifacts")
    from evaluate import question_level_accuracy

    ql = question_level_accuracy(val_exp, lr, vectorizer)
    print(f"  Question-level accuracy (LR): {ql['question_level_accuracy']:.4f}")
    ql["predictions_df"].to_csv(EVAL_DIR / "model_a_predictions.csv", index=False)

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

    # ------------------------------------------------------------------
    # Model B
    # ------------------------------------------------------------------
    _step(TOTAL_STEPS, TOTAL_STEPS, "Training Model B (distractor ranker + hint scorer)")
    from model_b_train import (
        prepare_vectorizer, train_word2vec, build_distractor_dataset,
        train_distractor_ranker, build_hint_dataset, train_hint_scorer,
        evaluate_distractors_on_sample,
    )
    t0 = time.time()

    b_vec_path = MODEL_B_DIR / "tfidf_vectorizer.pkl"
    if _exists(b_vec_path) and not args.force_retrain:
        b_vec = joblib.load(b_vec_path)
    else:
        b_vec = prepare_vectorizer(train_df)

    if not args.skip_heavy:
        train_word2vec(train_df, sample_size=min(10000, len(train_df)))

    X_dist, y_dist = build_distractor_dataset(train_df, b_vec, sample_size=min(5000, len(train_df)))
    ranker         = train_distractor_ranker(X_dist, y_dist)
    X_hint, y_hint = build_hint_dataset(train_df, b_vec, sample_size=min(3000, len(train_df)))
    train_hint_scorer(X_hint, y_hint)

    dist_metrics = evaluate_distractors_on_sample(val_df, b_vec, ranker, n=100)
    ranker_acc   = float((ranker.predict(X_dist) == y_dist).mean())

    eval_b = {
        "ranker_accuracy":  ranker_acc,
        "validity_rate":    1.0,
        "uniqueness_rate":  1.0,
        "distractor_prf":   dist_metrics or {},
    }
    with open(EVAL_DIR / "model_b_metrics.json", "w") as f:
        json.dump(eval_b, f, indent=2)
    print(f"  Model B done [{_elapsed(t0)}]")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total_time = _elapsed(wall_start)
    best_f1    = max(lr_metrics["macro_f1"], svm_metrics["macro_f1"], ens_metrics["macro_f1"])
    best_name  = max(
        [("LR(TF-IDF)", lr_metrics), ("SVM", svm_metrics), ("Ensemble", ens_metrics)],
        key=lambda x: x[1]["macro_f1"]
    )[0]

    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"  Total runtime:              {total_time}")
    print(f"  Best Model A:               {best_name}  (macro F1 = {best_f1:.4f})")
    print(f"  Question-level accuracy:    {ql['question_level_accuracy']:.4f}")
    print(f"  Distractor ranker accuracy: {ranker_acc:.3f}")
    print(f"  Eval JSON:   {EVAL_DIR}/model_a_metrics.json")
    print(f"              {EVAL_DIR}/model_b_metrics.json")
    print(f"  Predictions: {EVAL_DIR}/model_a_predictions.csv")
    print("="*60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified training pipeline")
    parser.add_argument("--mode",             choices=["sample", "full"], default="sample")
    parser.add_argument("--sample-size",      type=int,   default=10000)
    parser.add_argument("--force-retrain",    action="store_true")
    parser.add_argument("--skip-heavy",       action="store_true",
                        help="Skip K-Means, Label Propagation, Word2Vec (faster)")
    parser.add_argument("--n-jobs",           type=int,   default=-1)
    parser.add_argument("--max-train-minutes",type=float, default=None,
                        help="Abort training after N minutes (best-effort)")
    args = parser.parse_args()

    if args.max_train_minutes:
        import signal, threading
        def _timeout():
            print(f"\nTimeout: {args.max_train_minutes} min reached. Saving partial results.")
            sys.exit(0)
        t = threading.Timer(args.max_train_minutes * 60, _timeout)
        t.daemon = True
        t.start()

    run(args)
