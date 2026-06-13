"""
Evaluation module: all metric computations for Model A and Model B.
Import this in notebooks and inference.py — never recompute metrics inline.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    silhouette_score,
)


# ---------------------------------------------------------------------------
# Model A — Answer Verifier
# ---------------------------------------------------------------------------

def evaluate_model_a(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    """
    Returns accuracy, macro F1, exact match, precision, recall, confusion matrix.
    y_true / y_pred: binary arrays (1=correct option, 0=wrong).
    """
    return {
        "accuracy":         accuracy_score(y_true, y_pred),
        "macro_f1":         f1_score(y_true, y_pred, average="macro"),
        "exact_match":      float((y_true == y_pred).mean()),
        "precision":        precision_score(y_true, y_pred, zero_division=0),
        "recall":           recall_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def evaluate_model_a_multiclass(y_true_labels: list, y_pred_labels: list) -> dict:
    """
    Evaluate at the question level: y_true_labels and y_pred_labels are lists
    of answer letters (A/B/C/D) per question.
    """
    correct = sum(t == p for t, p in zip(y_true_labels, y_pred_labels))
    total   = len(y_true_labels)
    return {
        "accuracy":    correct / total,
        "exact_match": correct / total,
    }


# ---------------------------------------------------------------------------
# Model B — Distractor Generator
# ---------------------------------------------------------------------------

def evaluate_model_b_distractor(generated: list[list[str]], reference: list[list[str]]) -> dict:
    """
    generated:  list of lists — 3 generated distractors per sample.
    reference:  list of lists — 3 original wrong options per sample.
    Computes precision, recall, F1 based on exact token overlap.
    """
    precisions, recalls, f1s = [], [], []
    for gen, ref in zip(generated, reference):
        # Token-level overlap: a generated distractor "hits" a reference if
        # it shares at least one content token (len>3) with any reference option
        ref_tokens = set(
            t for r in ref
            for t in r.lower().split() if len(t) > 3
        )
        gen_tokens = set(
            t for g in gen
            for t in g.lower().split() if len(t) > 3
        )
        tp = len(gen_tokens & ref_tokens)
        p  = tp / max(len(gen_tokens), 1)
        r  = tp / max(len(ref_tokens), 1)
        f  = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)
    return {
        "precision": float(np.mean(precisions)),
        "recall":    float(np.mean(recalls)),
        "f1":        float(np.mean(f1s)),
    }


def distractor_ranker_accuracy(top_candidates: list[str], correct_answers: list[str]) -> float:
    """Fraction of samples where top-ranked distractor candidate != correct answer."""
    correct = sum(c.lower() != a.lower() for c, a in zip(top_candidates, correct_answers))
    return correct / len(correct_answers)


def distractor_diversity(distractors: list[list[str]], vectorizer) -> float:
    """
    Average pairwise cosine distance between the 3 distractors per sample.
    Higher = more diverse. Requires a fitted vectorizer.
    """
    from sklearn.metrics.pairwise import cosine_similarity
    distances = []
    for trio in distractors:
        if len(trio) < 2:
            continue
        vecs = vectorizer.transform(trio)
        sim  = cosine_similarity(vecs)
        n    = sim.shape[0]
        pairs = [(sim[i, j]) for i in range(n) for j in range(i+1, n)]
        distances.append(1 - np.mean(pairs))  # distance = 1 - similarity
    return float(np.mean(distances)) if distances else 0.0


# ---------------------------------------------------------------------------
# Model B — Hint Generator
# ---------------------------------------------------------------------------

def evaluate_model_b_hint(predicted_sentences: list[str], gold_sentences: list[str], k: int = 3) -> dict:
    """
    predicted_sentences: top-K hint sentences per sample (list of lists).
    gold_sentences: the single gold key sentence per sample (list of str).
    Returns Precision@K and average token overlap.
    """
    hits = []
    for pred, gold in zip(predicted_sentences, gold_sentences):
        gold_toks = set(gold.lower().split())
        hit = any(
            len(set(p.lower().split()) & gold_toks) / max(len(gold_toks), 1) > 0.5
            for p in (pred if isinstance(pred, list) else [pred])
        )
        hits.append(int(hit))
    return {
        f"precision_at_{k}": float(np.mean(hits)),
    }


def evaluate_hint_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """For regression-based hint scorer: R², RMSE, MAE."""
    return {
        "r2":   r2_score(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# Unsupervised / clustering
# ---------------------------------------------------------------------------

def evaluate_clustering(X, labels: np.ndarray) -> dict:
    """Silhouette score for K-Means or GMM output."""
    if len(set(labels)) < 2:
        return {"silhouette_score": None}
    return {
        "silhouette_score": float(silhouette_score(X, labels, sample_size=min(5000, len(labels))))
    }


def clustering_purity(y_true: np.ndarray, y_pred_clusters: np.ndarray) -> float:
    """Clustering purity: fraction of majority-class samples per cluster."""
    from collections import Counter
    total, correct = 0, 0
    for cluster_id in set(y_pred_clusters):
        mask   = y_pred_clusters == cluster_id
        counts = Counter(y_true[mask])
        correct += counts.most_common(1)[0][1]
        total   += mask.sum()
    return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Question-level accuracy (diagnostic — pick best option per question)
# ---------------------------------------------------------------------------

def question_level_accuracy(val_exp: "pd.DataFrame", classifier, vectorizer) -> dict:
    """
    For each original question, score all 4 option rows and pick the one with
    highest P(label=1). Compare chosen option to ground-truth answer.
    Returns question-level accuracy and a predictions DataFrame.
    """
    import pandas as pd
    import numpy as np
    from scipy.sparse import hstack, csr_matrix
    from sklearn.preprocessing import normalize
    from preprocessing import clean_text, tokenize, jaccard_overlap, question_type, answer_position

    results = []
    for qid, grp in val_exp.groupby("id"):
        if len(grp) != 4:
            continue
        grp = grp.reset_index(drop=True)

        # Build feature matrix for all 4 options
        rows_X = []
        for _, row in grp.iterrows():
            combined = row["combined_text"]
            art_v    = normalize(vectorizer.transform([row["article"]]))
            q_v      = normalize(vectorizer.transform([row["question"]]))
            opt_v    = normalize(vectorizer.transform([row["option_text"]]))
            X_tf     = vectorizer.transform([combined])
            cos_f    = np.array([[
                float(art_v.multiply(opt_v).sum()),
                float(q_v.multiply(opt_v).sum()),
                float(art_v.multiply(q_v).sum()),
            ]], dtype=np.float32)
            lex_f = np.array([[
                len(tokenize(row["option_text"])),
                jaccard_overlap(row["article"], row["option_text"]),
                jaccard_overlap(row["question"], row["option_text"]),
                question_type(row["question"]),
                answer_position(row["article"], row["option_text"]),
            ]], dtype=np.float32)
            rows_X.append(hstack([X_tf, csr_matrix(cos_f), csr_matrix(lex_f)]))

        from scipy.sparse import vstack
        X_all   = vstack(rows_X)
        probs   = classifier.predict_proba(X_all)[:, 1]
        best_i  = int(np.argmax(probs))
        chosen  = grp.loc[best_i, "option_label"]   # A/B/C/D
        correct = grp.loc[grp["label"] == 1, "option_label"].values
        true_opt = correct[0] if len(correct) else "?"

        results.append({
            "id":         qid,
            "true_answer": true_opt,
            "pred_answer": chosen,
            "correct":     chosen == true_opt,
            "confidence":  float(probs[best_i]),
        })

    df_results = pd.DataFrame(results)
    acc = float(df_results["correct"].mean()) if len(df_results) else 0.0
    return {
        "question_level_accuracy": acc,
        "n_questions":             len(df_results),
        "predictions_df":          df_results,
    }


# ---------------------------------------------------------------------------
# Save / load evaluation JSON
# ---------------------------------------------------------------------------

def save_eval_json(metrics: dict, path: "Path"):
    import json
    from pathlib import Path as _Path
    path = _Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Strip non-serialisable keys (e.g. DataFrames)
    clean = {k: v for k, v in metrics.items() if not hasattr(v, "to_dict")}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2, default=str)
    print(f"Evaluation saved -> {path}")
