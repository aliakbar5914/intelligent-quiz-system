"""
Unified inference API used by the Streamlit UI.
Loads saved models/vectorizers once and exposes predict functions.
"""

import time
import joblib
import numpy as np
from pathlib import Path
from preprocessing import clean_text, tokenize, jaccard_overlap, question_type, answer_position

# Resolve paths relative to project root regardless of working directory
_PROJECT_ROOT = Path(__file__).parent.parent
MODEL_A_DIR = _PROJECT_ROOT / "models" / "model_a" / "traditional"
MODEL_B_DIR = _PROJECT_ROOT / "models" / "model_b" / "traditional"

# ---------------------------------------------------------------------------
# Model loading (lazy - loaded on first call)
# ---------------------------------------------------------------------------

_cache = {}

def _load(key: str, path: Path):
    if key not in _cache:
        _cache[key] = joblib.load(path)
    return _cache[key]


def get_model_a_vectorizer():
    return _load("tfidf_a", MODEL_A_DIR / "tfidf_vectorizer.pkl")

def get_model_a_classifier():
    return _load("clf_a", MODEL_A_DIR / "best_classifier.pkl")

def get_model_b_vectorizer():
    return _load("tfidf_b", MODEL_B_DIR / "tfidf_vectorizer.pkl")

def get_model_b_ranker():
    return _load("ranker_b", MODEL_B_DIR / "distractor_ranker.pkl")

def get_model_b_hint_scorer():
    return _load("hint_scorer", MODEL_B_DIR / "hint_scorer.pkl")

def get_word2vec():
    try:
        from gensim.models import Word2Vec
        path = MODEL_B_DIR / "word2vec.model"
        if path.exists() and "w2v" not in _cache:
            _cache["w2v"] = Word2Vec.load(str(path))
        return _cache.get("w2v")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Model A - Answer verification
# ---------------------------------------------------------------------------

def verify_answer(article: str, question: str, options: dict) -> tuple:
    """
    Given article, question, options dict {'A':...,'B':...,'C':...,'D':...}.
    Returns (predicted_label, confidence, latency_seconds).
    Builds the same TF-IDF + cosine + lexical feature vector used during training.
    """
    from scipy.sparse import hstack, csr_matrix
    from sklearn.preprocessing import normalize

    vectorizer = get_model_a_vectorizer()
    classifier = get_model_a_classifier()
    t0         = time.time()
    best_label, best_prob = None, -1.0

    art_clean = clean_text(article)
    q_clean   = clean_text(question)
    art_vec   = normalize(vectorizer.transform([art_clean]))
    q_vec     = normalize(vectorizer.transform([q_clean]))

    for label, text in options.items():
        opt_clean = clean_text(text)
        combined  = art_clean + " " + art_clean + " " + q_clean + " " + opt_clean
        X_tfidf   = vectorizer.transform([combined])
        opt_vec   = normalize(vectorizer.transform([opt_clean]))

        cos_feats = np.array([[
            float(art_vec.multiply(opt_vec).sum()),
            float(q_vec.multiply(opt_vec).sum()),
            float(art_vec.multiply(q_vec).sum()),
        ]], dtype=np.float32)

        lex_feats = np.array([[
            len(tokenize(opt_clean)),
            jaccard_overlap(art_clean, opt_clean),
            jaccard_overlap(q_clean, opt_clean),
            question_type(q_clean),
            answer_position(art_clean, opt_clean),
        ]], dtype=np.float32)

        X    = hstack([X_tfidf, csr_matrix(cos_feats), csr_matrix(lex_feats)])
        prob = classifier.predict_proba(X)[0][1]
        if prob > best_prob:
            best_prob, best_label = prob, label

    return best_label, float(best_prob), time.time() - t0


# ---------------------------------------------------------------------------
# Model B - Distractor generation
# ---------------------------------------------------------------------------

def generate_distractors(article: str, question: str, correct_answer: str) -> list[str]:
    """
    Returns list of 3 distractor strings extracted and ranked from the article.
    Falls back to frequency-based substitution if ranker unavailable.
    """
    try:
        vectorizer = get_model_b_vectorizer()
        ranker     = get_model_b_ranker()
        return _ml_distractor_pipeline(article, question, correct_answer, vectorizer, ranker)
    except Exception:
        return _frequency_distractor_fallback(article, correct_answer)


def _ml_distractor_pipeline(article: str, question: str, correct_answer: str, vectorizer, ranker) -> list[str]:
    """Extract candidates -> featurize with distractor_features_v2 -> rank -> return top-3."""
    from model_b_features import extract_candidates_v2, distractor_features_v2, is_valid_candidate

    candidates = extract_candidates_v2(article, correct_answer, question)

    # Augment with Word2Vec nearest-neighbour candidates (spec requirement)
    w2v = get_word2vec()
    if w2v is not None:
        try:
            for tok in tokenize(correct_answer):
                if tok in w2v.wv:
                    candidates += [w for w, _ in w2v.wv.most_similar(tok, topn=5)]
        except Exception:
            pass
    candidates = list(dict.fromkeys(candidates))  # deduplicate, preserve insertion order

    if len(candidates) < 3:
        candidates += _frequency_distractor_fallback(article, correct_answer)
        candidates = list(dict.fromkeys(candidates))

    scored = []
    for cand in candidates:
        if not is_valid_candidate(cand, correct_answer):
            continue
        try:
            feat  = distractor_features_v2(cand, correct_answer, question, article, vectorizer)
            score = ranker.predict_proba(feat.reshape(1, -1))[0][1]
            scored.append((cand, score))
        except Exception:
            pass

    scored.sort(key=lambda x: x[1], reverse=True)
    return _clean_distractors([c for c, _ in scored], correct_answer, n=3)


def _clean_distractors(candidates: list[str], correct_answer: str, n: int = 3) -> list[str]:
    """
    Filter and return n distractors that are plausible alternatives to correct_answer.
    Enforces token-count similarity so single-word distractors don't appear when the
    correct answer is a multi-word phrase, and vice versa.
    """
    import re
    ans_clean  = correct_answer.strip().lower()
    ans_words  = ans_clean.split()
    ans_wcount = len(ans_words)
    # Allow distractors whose word count is within [floor(ans/2), ans*2] (min 1)
    min_words  = max(1, ans_wcount // 2)
    max_words  = max(6, ans_wcount * 2)

    seen  = set()
    clean = []

    for cand in candidates:
        c = str(cand).strip()
        if not c:
            continue
        # Character length bounds
        if len(c) < 3 or len(c) > 100:
            continue
        # Digit-heavy strings
        if sum(ch.isdigit() for ch in c) / max(len(c), 1) > 0.4:
            continue
        # Must be alphabetic (spaces and hyphens allowed)
        if not re.match(r"^[A-Za-z][A-Za-z\s\-\']*$", c):
            continue
        # Word count must be compatible with the answer's word count
        c_words = c.split()
        if not (min_words <= len(c_words) <= max_words):
            continue
        # Must not equal / subsume / be subsumed by the correct answer
        c_low = c.lower()
        if c_low == ans_clean or c_low in ans_clean or ans_clean in c_low:
            continue
        # Deduplicate case-insensitively
        key = c_low
        if key in seen:
            continue
        seen.add(key)
        clean.append(c)
        if len(clean) == n:
            break

    # Fallback: generic multi-word phrases so length constraint is still met
    fallbacks = [
        "something else",
        "another option",
        "a different reason",
        "none of these",
    ]
    for fb in fallbacks:
        if len(clean) >= n:
            break
        fb_words = fb.split()
        if not (min_words <= len(fb_words) <= max_words):
            continue
        if fb not in seen:
            clean.append(fb)
            seen.add(fb)

    return clean[:n]


def _extract_candidates(article: str, correct_answer: str) -> list[str]:
    """Extract noun-like phrases from article that differ from the correct answer."""
    from collections import Counter
    tokens    = tokenize(article)
    ans_toks  = set(tokenize(correct_answer))
    counter   = Counter(tokens)
    stopwords = {
        "the","a","an","is","was","are","were","be","been","being",
        "have","has","had","do","does","did","will","would","could",
        "should","may","might","shall","can","of","in","on","at","to",
        "for","with","by","from","as","it","its","this","that","these",
        "those","and","or","but","not","he","she","they","we","i","you",
    }
    candidates = [
        tok for tok, _ in counter.most_common(50)
        if tok not in stopwords and tok not in ans_toks and len(tok) > 3
    ]
    return candidates


def _frequency_distractor_fallback(article: str, correct_answer: str) -> list[str]:
    """
    Frequency-based fallback: returns candidate phrases that roughly match the
    word-count of correct_answer so they pass the length filter in _clean_distractors.
    """
    from collections import Counter
    ans_wcount = len(correct_answer.split())
    tokens     = tokenize(article)
    ans_toks   = set(tokenize(correct_answer))

    if ans_wcount <= 1:
        # Single-word answer: return frequent content words
        counter = Counter(t for t in tokens if len(t) > 4 and t not in ans_toks)
        return [tok for tok, _ in counter.most_common(6)]
    else:
        # Multi-word answer: build bigrams/trigrams from the article
        candidates = []
        for size in (2, 3):
            for i in range(len(tokens) - size + 1):
                phrase = " ".join(tokens[i:i + size])
                if not set(tokens[i:i + size]).issubset(ans_toks):
                    candidates.append(phrase)
        counter = Counter(candidates)
        return [p for p, _ in counter.most_common(9)]


# ---------------------------------------------------------------------------
# Model B - Hint generation
# ---------------------------------------------------------------------------

def generate_hints(article: str, question: str, correct_answer: str) -> list[str]:
    """
    Returns 3 graduated hint strings extracted from the article.
    Uses hint_scorer.pkl (trained model) to score sentences.
    Hint 1 = least relevant (general clue), Hint 3 = most relevant (near answer).
    Falls back to heuristic scoring if the model cannot be loaded.
    """
    sentences = [s.strip() for s in article.split(".") if len(s.strip()) > 20]
    if not sentences:
        return ["Re-read the passage carefully.", "Focus on key details.", "Look near the answer."]

    try:
        from model_b_features import hint_features_v2
        vectorizer = get_model_b_vectorizer()
        scorer     = get_model_b_hint_scorer()

        scored = []
        for i, sent in enumerate(sentences):
            pos  = i / max(len(sentences) - 1, 1)
            feat = hint_features_v2(sent, question, correct_answer, pos, vectorizer)
            prob = float(scorer.predict_proba(feat.reshape(1, -1))[0][1])
            scored.append((sent, prob))

    except Exception:
        # Heuristic fallback — keyword overlap scoring
        q_toks = set(tokenize(question))
        scored = []
        for i, sent in enumerate(sentences):
            sent_toks    = set(tokenize(sent))
            overlap      = len(sent_toks & q_toks) / max(len(q_toks), 1)
            position     = i / max(len(sentences) - 1, 1)
            length_score = min(len(sent_toks) / 20, 1.0)
            score        = 0.6 * overlap + 0.2 * (1 - position) + 0.2 * length_score
            scored.append((sent, score))

    # Enforce positional diversity: split passage into thirds, pick the best-scoring
    # sentence from each third.  This prevents all three hints clustering at the same
    # spot (e.g. the opening sentence dominating all buckets when it contains many
    # Q+A tokens despite being generic background context).
    n = len(scored)
    thirds = [
        scored[:max(1, n // 3)],
        scored[max(1, n // 3): max(2, 2 * n // 3)],
        scored[max(2, 2 * n // 3):],
    ]
    hints = []
    for bucket in thirds:
        if bucket:
            # lowest scorer in this third = most general within the region
            hints.append(min(bucket, key=lambda x: x[1])[0])
        else:
            # shouldn't happen, but guard against empty buckets
            hints.append(scored[0][0])

    # Guarantee we always return exactly 3 distinct sentences
    seen_hints: set[str] = set()
    result = []
    for h in hints:
        if h not in seen_hints:
            result.append(h)
            seen_hints.add(h)
    # Fill any remaining slots from the full ranked list
    for sent, _ in sorted(scored, key=lambda x: x[1], reverse=True):
        if len(result) >= 3:
            break
        if sent not in seen_hints:
            result.append(sent)
            seen_hints.add(sent)

    return result[:3]

