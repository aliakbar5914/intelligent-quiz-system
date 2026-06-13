"""
Unit tests for preprocessing and inference utilities.
Run: python -m pytest tests/
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessing import (
    clean_text, tokenize, jaccard_overlap,
    question_type, answer_position, build_onehot_vocab, onehot_encode,
)


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

def test_clean_text_lowercases():
    assert clean_text("Hello WORLD!") == "hello world"

def test_clean_text_removes_punctuation():
    assert "," not in clean_text("cats, dogs, and birds.")

def test_tokenize_returns_list():
    result = tokenize("The quick brown fox")
    assert isinstance(result, list)
    assert "quick" in result

def test_jaccard_overlap_identical():
    assert jaccard_overlap("cat sat on mat", "cat sat on mat") == 1.0

def test_jaccard_overlap_disjoint():
    assert jaccard_overlap("apple orange", "cat dog") == 0.0

def test_jaccard_overlap_partial():
    score = jaccard_overlap("cat sat", "cat mat")
    assert 0 < score < 1

def test_question_type_what():
    assert question_type("what is the capital of france") == 0

def test_question_type_who():
    assert question_type("who wrote hamlet") == 1

def test_question_type_unknown():
    assert question_type("the blank is filled by") == 7

def test_answer_position_found():
    pos = answer_position("the student studied hard", "student")
    assert 0.0 <= pos <= 1.0

def test_answer_position_not_found():
    pos = answer_position("cats and dogs", "elephant")
    assert pos == 1.0


# ---------------------------------------------------------------------------
# One-hot encoding tests
# ---------------------------------------------------------------------------

def test_onehot_vocab_size():
    texts = ["the cat sat", "the dog ran", "a bird flew"]
    vocab = build_onehot_vocab(texts, max_vocab=10)
    assert len(vocab) <= 10

def test_onehot_encode_shape():
    texts = ["cat sat", "dog ran"]
    vocab = build_onehot_vocab(texts, max_vocab=5)
    matrix = onehot_encode(texts, vocab)
    assert matrix.shape == (2, len(vocab))

def test_onehot_encode_binary():
    texts = ["cat sat on mat"]
    vocab = build_onehot_vocab(texts, max_vocab=10)
    matrix = onehot_encode(texts, vocab)
    assert set(matrix.flatten().tolist()).issubset({0.0, 1.0})


# ---------------------------------------------------------------------------
# Evaluate module tests
# ---------------------------------------------------------------------------

def test_evaluate_model_a_perfect():
    from evaluate import evaluate_model_a
    y = np.array([0, 1, 0, 1])
    m = evaluate_model_a(y, y)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0

def test_evaluate_clustering_returns_score():
    from evaluate import evaluate_clustering
    X      = np.random.rand(100, 10)
    labels = np.array([0]*50 + [1]*50)
    result = evaluate_clustering(X, labels)
    assert "silhouette_score" in result

def test_clustering_purity_perfect():
    from evaluate import clustering_purity
    y_true    = np.array([0, 0, 1, 1])
    y_cluster = np.array([0, 0, 1, 1])
    assert clustering_purity(y_true, y_cluster) == 1.0
