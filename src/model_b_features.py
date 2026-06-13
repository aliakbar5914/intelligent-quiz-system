"""
Shared Model B feature engineering.
Imported by model_b_train.py AND inference.py — keep logic identical in both.
"""

import re
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import clean_text, tokenize, jaccard_overlap

# ---------------------------------------------------------------------------
# Stopwords
# ---------------------------------------------------------------------------

STOPWORDS = {
    "the","a","an","is","was","are","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","of","in","on","at","to",
    "for","with","by","from","as","it","its","this","that","these",
    "those","and","or","but","not","he","she","they","we","i","you",
    "his","her","their","our","your","all","each","every","said",
    "mr","mrs","ms","one","two","three","also","just","so","very",
    "more","about","up","out","then","than","when","if","no","my",
    "been","after","before","which","who","what","how","where","why",
}

# ---------------------------------------------------------------------------
# Candidate extraction
# ---------------------------------------------------------------------------

def _ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def extract_candidates_v2(
    article: str,
    correct_answer: str,
    question: str = "",
    top_n: int = 40,
) -> list[str]:
    """
    Extract candidate distractors:
    1. Capitalized phrases (proper nouns) from raw text
    2. Clean unigrams (content words, freq >= 2)
    3. Bigrams (freq >= 2)
    4. Trigrams (freq >= 2)
    5. Question-relevant words (appear in both article and question)
    """
    ans_toks = set(tokenize(correct_answer))
    q_toks   = set(tokenize(question)) - STOPWORDS

    candidates: list[str] = []

    # --- 1. Capitalized phrases from original text ---
    for phrase in re.findall(r'\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b', article):
        p = phrase.strip()
        if 3 <= len(p) <= 60 and set(tokenize(p)) - ans_toks:
            candidates.append(p)

    # --- Tokenize for ngrams ---
    tokens = [t for t in tokenize(article) if t not in STOPWORDS and len(t) >= 3]
    counter = Counter(tokens)

    # --- 2. Unigrams ---
    for tok, freq in counter.most_common(top_n):
        if tok not in ans_toks and freq >= 2:
            candidates.append(tok)

    # --- 3. Bigrams ---
    bg_counter = Counter(_ngrams(tokens, 2))
    for bg, freq in bg_counter.most_common(20):
        if freq >= 2:
            bg_toks = set(bg.split())
            if not bg_toks.issubset(ans_toks):
                candidates.append(bg)

    # --- 4. Trigrams ---
    tg_counter = Counter(_ngrams(tokens, 3))
    for tg, freq in tg_counter.most_common(10):
        if freq >= 2:
            tg_toks = set(tg.split())
            if not tg_toks.issubset(ans_toks):
                candidates.append(tg)

    # --- 5. Question-relevant words ---
    for tok in q_toks:
        if tok in counter and tok not in ans_toks:
            candidates.append(tok)

    # Deduplicate, preserve order
    seen, result = set(), []
    for c in candidates:
        key = c.lower().strip()
        if key and key not in seen:
            seen.add(key)
            result.append(c)

    return result


# ---------------------------------------------------------------------------
# Candidate cleaning / validation
# ---------------------------------------------------------------------------

def is_valid_candidate(cand: str, correct_answer: str) -> bool:
    """Return True if candidate is acceptable as a distractor."""
    c = cand.strip()
    if not c:
        return False

    # Length guard
    if len(c) < 3 or len(c) > 80:
        return False

    # Merged artifact: any word longer than 20 chars is broken
    for word in c.split():
        if len(word) > 20:
            return False

    # Broken spacing: "o f", "t he" — single-char words dominate
    words = c.split()
    if len(words) > 1 and sum(1 for w in words if len(w) == 1) / len(words) > 0.4:
        return False

    # Digit-heavy (skip numbers unless answer is numeric)
    digit_ratio = sum(ch.isdigit() for ch in c) / max(len(c), 1)
    if digit_ratio > 0.35:
        return False

    # Must have at least one alphabetic char
    if not any(ch.isalpha() for ch in c):
        return False

    # No structural punctuation
    if re.search(r'[<>{}\[\]\\|^~`@#$%&*+=_]', c):
        return False

    # Not same as / subsumed by correct answer
    ans = correct_answer.strip().lower()
    cl  = c.lower()
    if cl == ans:
        return False
    if len(cl) > 5 and cl in ans:
        return False
    if len(ans) > 5 and ans in cl:
        return False

    # Not mostly stopwords
    toks = tokenize(c)
    if toks and sum(1 for t in toks if t in STOPWORDS) / len(toks) > 0.8:
        return False

    return True


def normalize_candidate(cand: str) -> str:
    """Normalize whitespace."""
    return " ".join(cand.split())


# ---------------------------------------------------------------------------
# Distractor features  (DISTRACTOR_FEATURE_COUNT = 12)
# ---------------------------------------------------------------------------

DISTRACTOR_FEATURE_COUNT = 12


def distractor_features_v2(
    candidate: str,
    correct_answer: str,
    question: str,
    article: str,
    vectorizer,
) -> np.ndarray:
    """
    12-feature vector for distractor ranking.
    Logic here MUST match what is used at inference time.
    """
    c_cl  = clean_text(candidate)
    a_cl  = clean_text(correct_answer)
    q_cl  = clean_text(question)
    ar_cl = clean_text(article)
    qa_cl = q_cl + " " + a_cl

    cand_v = vectorizer.transform([c_cl])
    ans_v  = vectorizer.transform([a_cl])
    q_v    = vectorizer.transform([q_cl])
    qa_v   = vectorizer.transform([qa_cl])

    f1  = float(cosine_similarity(cand_v, ans_v)[0][0])          # sim w/ answer
    f2  = float(cosine_similarity(cand_v, q_v)[0][0])            # sim w/ question
    f3  = float(cosine_similarity(cand_v, qa_v)[0][0])           # sim w/ Q+A
    f4  = len(set(correct_answer.lower()) & set(candidate.lower())) / max(len(set(correct_answer.lower())), 1)
    f5  = jaccard_overlap(q_cl, c_cl)                            # Jaccard w/ Q
    f6  = jaccard_overlap(a_cl, c_cl)                            # Jaccard w/ A
    f7  = abs(len(candidate) - len(correct_answer)) / max(len(correct_answer), 1)
    c_t = tokenize(c_cl); a_t = tokenize(a_cl)
    f8  = abs(len(c_t) - len(a_t)) / max(len(a_t), 1)           # token count diff
    f9  = ar_cl.count(c_cl) / max(len(tokenize(ar_cl)), 1)       # passage freq
    f10 = float(c_cl in q_cl)                                    # appears in question
    f11 = float(bool(candidate) and bool(correct_answer) and
                candidate[0].isupper() == correct_answer[0].isupper())
    f12 = 1.0 / (1.0 + abs(len(c_t) - len(a_t)))               # token-length similarity

    return np.array([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12],
                    dtype=np.float32)


# ---------------------------------------------------------------------------
# Hint features  (HINT_FEATURE_COUNT = 11)
# ---------------------------------------------------------------------------

HINT_FEATURE_COUNT = 11


def hint_features_v2(
    sentence: str,
    question: str,
    answer: str,
    position: float,
    vectorizer,
) -> np.ndarray:
    """
    11-feature vector for hint scoring.
    Logic here MUST match what is used at inference time.
    """
    s_cl  = clean_text(sentence)
    q_cl  = clean_text(question)
    a_cl  = clean_text(answer)
    qa_cl = q_cl + " " + a_cl

    s_v  = vectorizer.transform([s_cl])
    q_v  = vectorizer.transform([q_cl])
    a_v  = vectorizer.transform([a_cl])
    qa_v = vectorizer.transform([qa_cl])

    s_toks = set(tokenize(s_cl))
    q_toks = set(tokenize(q_cl)) - STOPWORDS
    a_toks = set(tokenize(a_cl))
    qa_toks = q_toks | a_toks

    f1  = len(s_toks & q_toks) / max(len(q_toks), 1)            # Q keyword overlap
    f2  = len(s_toks & a_toks) / max(len(a_toks), 1)            # A overlap
    f3  = len(s_toks & qa_toks) / max(len(qa_toks), 1)          # Q+A overlap
    f4  = float(cosine_similarity(s_v, q_v)[0][0])              # TF-IDF sim w/ Q
    f5  = float(cosine_similarity(s_v, a_v)[0][0])              # TF-IDF sim w/ A
    f6  = float(cosine_similarity(s_v, qa_v)[0][0])             # TF-IDF sim w/ Q+A
    f7  = float(a_cl in s_cl and len(a_cl) > 3)                 # contains exact answer
    f8  = position                                                # sentence position
    f9  = min(len(s_toks) / 25.0, 1.0)                          # normalised length
    f10 = min(len([t for t in s_toks if t not in STOPWORDS]) / 10.0, 1.0)
    f11 = float(len(s_toks) < 5)                                 # too-short flag

    return np.array([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11],
                    dtype=np.float32)


def hint_label(sentence: str, question: str, answer: str, vectorizer) -> int:
    """
    Improved hint label: positive if genuinely relevant to answer+question.
    """
    s_cl  = clean_text(sentence)
    a_cl  = clean_text(answer)
    q_cl  = clean_text(question)
    qa_cl = q_cl + " " + a_cl

    s_toks  = set(tokenize(s_cl))
    a_toks  = set(tokenize(a_cl))
    q_toks  = set(tokenize(q_cl)) - STOPWORDS

    # Exact answer in sentence
    if a_cl in s_cl and len(a_cl) > 3:
        return 1

    # Multiple answer tokens match
    ans_match = len(s_toks & a_toks)
    if len(a_toks) > 1 and ans_match >= max(2, len(a_toks) * 0.5):
        return 1

    # High combined Q+A overlap
    qa_toks = q_toks | a_toks
    if qa_toks and len(s_toks & qa_toks) / len(qa_toks) >= 0.25:
        return 1

    # TF-IDF similarity with Q+A
    try:
        s_v  = vectorizer.transform([s_cl])
        qa_v = vectorizer.transform([qa_cl])
        if float(cosine_similarity(s_v, qa_v)[0][0]) >= 0.15:
            return 1
    except Exception:
        pass

    return 0
