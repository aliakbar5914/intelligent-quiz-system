"""
Streamlit UI - Intelligent Reading Comprehension & Quiz Generation System
Run: streamlit run ui/app.py
"""

import sys
import time
import random
import pandas as pd
import streamlit as st
from pathlib import Path

_SRC = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(_SRC))

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RC Quiz System",
    page_icon="ðŸ“š",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def _init_state():
    defaults = {
        "article": "",
        "question": "",
        "options": {},
        "correct_answer": "",
        "distractors": [],
        "hints": [],
        "user_answer": None,
        "checked": False,
        "hints_revealed": 0,
        "session_log": [],
        "inference_latency": 0.0,
        "model_a_preds": [],
        "model_b_preds": [],
        "sample_seed": random.randint(0, 99999),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

SCREENS = ["Article Input", "Quiz", "Hints", "Dashboard"]
screen = st.sidebar.radio("Navigate", SCREENS)
st.sidebar.markdown("---")
st.sidebar.caption("AL2002 AI Lab | FAST NUCES 2026")

# ---------------------------------------------------------------------------
# Lazy imports (only after sys.path set)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading models...")
def load_models():
    try:
        import inference as inf
        inf.get_model_a_vectorizer()
        inf.get_model_a_classifier()
        return inf, None
    except Exception as e:
        return None, str(e)

_PROJECT_ROOT = Path(__file__).parent.parent

@st.cache_data(show_spinner=False)
def load_random_sample(seed: int):
    try:
        # Prefer processed/ (Kaggle split) over raw/ (HuggingFace legacy)
        for candidate in [
            _PROJECT_ROOT / "data" / "processed" / "test.csv",
            _PROJECT_ROOT / "data" / "raw"       / "test.csv",
        ]:
            if candidate.exists():
                df = pd.read_csv(candidate, encoding="utf-8")
                row = df.sample(1, random_state=seed).iloc[0]
                return row
        return None
    except Exception:
        return None

# ---------------------------------------------------------------------------
# Screen 1 - Article Input
# ---------------------------------------------------------------------------

if screen == "Article Input":
    st.title("Reading Comprehension Quiz Generator")
    st.markdown("Paste a reading passage, upload a `.txt` file, or load a random sample from the RACE dataset.")

    col1, col2 = st.columns([3, 1])

    with col2:
        if st.button("Load Random Sample", use_container_width=True):
            st.session_state.sample_seed = random.randint(0, 99999)
            row = load_random_sample(st.session_state.sample_seed)
            if row is not None:
                st.session_state.article  = str(row["article"])
                st.session_state.question = str(row["question"])
                correct = str(row["answer"]).strip().upper()
                st.session_state.correct_answer = str(row[correct])
                st.session_state.options = {
                    "A": str(row["A"]), "B": str(row["B"]),
                    "C": str(row["C"]), "D": str(row["D"]),
                }
                st.session_state.checked        = False
                st.session_state.hints_revealed = 0
                st.session_state.user_answer    = None
                st.success("Sample loaded.")
            else:
                st.error("Could not load sample. Make sure data/raw/test.csv exists.")

    # File upload — takes priority over pasted text when present
    uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"], label_visibility="collapsed")
    uploaded_text = None
    if uploaded_file is not None:
        try:
            uploaded_text = uploaded_file.read().decode("utf-8")
            st.info(f"Using uploaded file: **{uploaded_file.name}** ({len(uploaded_text):,} characters). "
                    "The text area below is ignored while a file is uploaded.")
        except UnicodeDecodeError:
            st.error("Could not read the uploaded file. Please make sure it is a plain UTF-8 encoded .txt file.")
            uploaded_text = None

    article_input = st.text_area(
        "Reading Passage",
        value=st.session_state.article,
        height=300,
        placeholder="Paste your article here...",
        disabled=uploaded_text is not None,
    )

    # Resolve which source to use: uploaded file > pasted text
    active_article = uploaded_text if uploaded_text is not None else article_input

    if st.button("Generate Quiz", type="primary", use_container_width=True):
        if not active_article.strip():
            st.warning("Please enter a reading passage before generating the quiz.")
        else:
            st.session_state.article        = active_article
            st.session_state.checked        = False
            st.session_state.hints_revealed = 0
            st.session_state.user_answer    = None
            # Custom uploaded/pasted text has no pre-loaded question
            if uploaded_text is not None:
                st.session_state.question       = ""
                st.session_state.correct_answer = ""

            with st.spinner("Running AI models - please wait..."):
                try:
                    import inference as inf
                    t0 = time.time()

                    # If no pre-loaded question, use template-based question generator
                    if not st.session_state.question:
                        from model_a_train import generate_question
                        correct_ans = st.session_state.correct_answer or ""
                        if not correct_ans:
                            # Extract most frequent content word as proxy answer
                            from collections import Counter
                            from preprocessing import tokenize as _tok
                            cnt = Counter(t for t in _tok(active_article) if len(t) > 4)
                            correct_ans = cnt.most_common(1)[0][0] if cnt else "the passage"
                        st.session_state.question = generate_question(active_article, correct_ans)
                        st.session_state.correct_answer = correct_ans

                    correct_ans = st.session_state.correct_answer or "the passage"

                    distractors = inf.generate_distractors(
                        active_article,
                        st.session_state.question,
                        correct_ans,
                    )
                    hints = inf.generate_hints(
                        active_article,
                        st.session_state.question,
                        correct_ans,
                    )

                    st.session_state.distractors       = distractors
                    st.session_state.hints             = hints
                    st.session_state.inference_latency = time.time() - t0
                    st.success("Quiz generated! Navigate to the Quiz screen.")
                except Exception as e:
                    st.error(f"Model error: {e}. Make sure models are trained first.")

# ---------------------------------------------------------------------------
# Screen 2 - Quiz
# ---------------------------------------------------------------------------

elif screen == "Quiz":
    st.title(" Quiz")

    if not st.session_state.article:
        st.info("No article loaded. Go to Article Input first.")
    else:
        st.markdown(f"**Passage:**\n\n{st.session_state.article[:600]}{'...' if len(st.session_state.article) > 600 else ''}")
        st.markdown("---")
        st.markdown(f"**Question:** {st.session_state.question}")

        # Build shuffled option list: correct + distractors
        correct_text = st.session_state.correct_answer
        distractors  = st.session_state.distractors or ["Option B", "Option C", "Option D"]
        all_options  = [correct_text] + distractors[:3]

        random.seed(42)
        random.shuffle(all_options)
        option_labels = {chr(65 + i): opt for i, opt in enumerate(all_options)}

        user_choice = st.radio(
            "Select your answer:",
            options=list(option_labels.keys()),
            format_func=lambda k: f"{k}. {option_labels[k]}",
            index=None,
            key="quiz_radio",
        )
        st.session_state.user_answer = user_choice

        if st.button("Check Answer", type="primary"):
            if not user_choice:
                st.warning("Please select an option before checking.")
            else:
                st.session_state.checked = True
                with st.spinner("Verifying with Model A..."):
                    try:
                        import inference as inf
                        pred, conf, lat = inf.verify_answer(
                            st.session_state.article,
                            st.session_state.question,
                            option_labels,
                        )
                        user_text    = option_labels[user_choice]
                        correct_text = st.session_state.correct_answer
                        is_correct   = (user_text.strip().lower() == correct_text.strip().lower())

                        correct_label = next(
                            (k for k, v in option_labels.items()
                             if v.strip().lower() == correct_text.strip().lower()),
                            "?"
                        )
                        is_correct = (user_text.strip().lower() == correct_text.strip().lower())
                        model_agrees = (pred == correct_label)

                        if is_correct:
                            st.success(f"Correct! The answer is **{user_choice}**.")
                        else:
                            st.error(f"Incorrect. The correct answer is **{correct_label}. {correct_text}**")

                        # Rich Model A result panel
                        st.markdown("---")
                        st.markdown("**Model A Verification Details**")
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.metric("User Selected", user_choice)
                            st.metric("Ground-Truth Answer", correct_label)
                            st.metric("User Result", "Correct ✓" if is_correct else "Incorrect ✗")
                        with col_b:
                            st.metric("Model A Best Option", pred)
                            st.metric("Model A Confidence", f"{conf:.1%}")
                            st.metric("Model A Agrees with GT", "Yes ✓" if model_agrees else "No ✗")

                        # Log to session
                        st.session_state.session_log.append({
                            "article_snippet": st.session_state.article[:80],
                            "question":        st.session_state.question,
                            "user_answer":     user_choice,
                            "correct_answer":  correct_label if not is_correct else user_choice,
                            "result":          "Correct" if is_correct else "Incorrect",
                            "latency_s":       round(lat, 3),
                        })
                    except Exception as e:
                        st.error(f"Verification error: {e}")

# ---------------------------------------------------------------------------
# Screen 3 - Hints
# ---------------------------------------------------------------------------

elif screen == "Hints":
    st.title("Hints")

    if not st.session_state.hints:
        st.info("No hints available. Generate a quiz first from the Article Input screen.")
    else:
        hints = st.session_state.hints
        st.markdown("Use hints progressively. Each hint is more specific than the last.")

        for i, hint_text in enumerate(hints[:3], start=1):
            label = ["General Clue", "More Specific", "Near the Answer"][i - 1]
            if st.session_state.hints_revealed >= i:
                with st.expander(f"Hint {i} - {label}", expanded=True):
                    st.write(hint_text)
            else:
                if st.button(f"Reveal Hint {i}", key=f"hint_btn_{i}"):
                    st.session_state.hints_revealed = i
                    st.rerun()

        if st.session_state.hints_revealed >= 3:
            st.markdown("---")
            if st.button("Reveal Answer", type="primary"):
                st.success(f"The correct answer is: **{st.session_state.correct_answer}**")

# ---------------------------------------------------------------------------
# Screen 4 - Developer Dashboard
# ---------------------------------------------------------------------------

elif screen == "Dashboard":
    st.title("Developer / Analytics Dashboard")

    import json as _json

    EVAL_DIR = _PROJECT_ROOT / "outputs" / "evaluation"

    # ---- Session metrics ----
    st.subheader("Session Metrics")
    col1, col2, col3 = st.columns(3)
    log = st.session_state.session_log
    total   = len(log)
    correct = sum(1 for r in log if r["result"] == "Correct")
    avg_lat = sum(r["latency_s"] for r in log) / max(total, 1)
    col1.metric("Questions Attempted", total)
    col2.metric("Correct Answers", f"{correct}/{total}")
    col3.metric("Avg Latency (s)", f"{avg_lat:.3f}")

    if log:
        log_df = pd.DataFrame(log)
        st.dataframe(log_df, use_container_width=True)
        csv = log_df.to_csv(index=False).encode("utf-8")
        st.download_button("Export Session Log (CSV)", data=csv, file_name="session_log.csv", mime="text/csv")
    else:
        st.info("No session data yet. Answer some questions in the Quiz screen.")

    # ---- Model A saved evaluation ----
    st.markdown("---")
    st.subheader("Model A — Saved Evaluation Metrics")
    ma_path = EVAL_DIR / "model_a_metrics.json"
    if ma_path.exists():
        with open(ma_path) as f:
            ma = _json.load(f)

        st.markdown("**Option-Level Performance**")
        models_data = []
        for mname, mdict in ma.get("option_level", {}).items():
            if isinstance(mdict, dict):
                models_data.append({
                    "Model": mname,
                    "Accuracy":   f"{mdict.get('accuracy', 0):.4f}",
                    "Macro F1":   f"{mdict.get('macro_f1', 0):.4f}",
                    "Precision":  f"{mdict.get('precision', 0):.4f}",
                    "Recall":     f"{mdict.get('recall', 0):.4f}",
                })
        if models_data:
            st.dataframe(pd.DataFrame(models_data), use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Question-Level Accuracy (LR)",
                      f"{ma.get('question_level_accuracy_LR', 0):.4f}")
        with col_b:
            st.metric("Val Questions Evaluated",
                      ma.get("n_val_questions", "—"))

        st.markdown("**Clustering Results**")
        clust = ma.get("clustering", {})
        if clust:
            clust_df = pd.DataFrame([
                {"k": k, "Silhouette": f"{v.get('silhouette_score', 0):.3f}",
                 "Purity": f"{v.get('purity', 0):.3f}"}
                for k, v in clust.items()
            ])
            st.dataframe(clust_df, use_container_width=True)

        st.markdown("**Confusion Matrices**")
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")

        cm_models = {
            name: mdict["confusion_matrix"]
            for name, mdict in ma.get("option_level", {}).items()
            if isinstance(mdict, dict) and "confusion_matrix" in mdict
        }
        if cm_models:
            n_cms  = len(cm_models)
            fig, axes = plt.subplots(1, n_cms, figsize=(4 * n_cms, 4))
            if n_cms == 1:
                axes = [axes]
            for ax, (mname, cm) in zip(axes, cm_models.items()):
                cm_arr = [[cm[0][0], cm[0][1]], [cm[1][0], cm[1][1]]]
                im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
                ax.set_title(mname, fontsize=9)
                ax.set_xlabel("Predicted"); ax.set_ylabel("True")
                ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
                ax.set_xticklabels(["Neg", "Pos"]); ax.set_yticklabels(["Neg", "Pos"])
                for i in range(2):
                    for j in range(2):
                        ax.text(j, i, str(cm_arr[i][j]),
                                ha="center", va="center",
                                color="white" if cm_arr[i][j] > cm_arr[0][0] / 2 else "black",
                                fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No confusion matrix data found in saved metrics.")
    else:
        st.warning("No Model A evaluation found. Run `python src/model_a_train.py` first.")

    # ---- Model B saved evaluation ----
    st.markdown("---")
    st.subheader("Model B — Saved Evaluation Metrics")
    mb_path = EVAL_DIR / "model_b_metrics.json"
    if mb_path.exists():
        with open(mb_path) as f:
            mb = _json.load(f)
        cols = st.columns(3)
        cols[0].metric("Distractor Validity Rate",  f"{mb.get('validity_rate', 0):.1%}")
        cols[1].metric("Distractor Uniqueness Rate", f"{mb.get('uniqueness_rate', 0):.1%}")
        cols[2].metric("Ranker Train Accuracy",      f"{mb.get('ranker_accuracy', 0):.3f}")
        if "distractor_prf" in mb:
            prf = mb["distractor_prf"]
            st.markdown(f"Distractor P/R/F1: **{prf.get('precision',0):.3f}** / "
                        f"**{prf.get('recall',0):.3f}** / **{prf.get('f1',0):.3f}**")
    else:
        st.warning("No Model B evaluation found. Run `python src/model_b_train.py` first.")

    # ---- Model status ----
    st.markdown("---")
    st.subheader("Model Status")
    try:
        import inference as inf
        inf.get_model_a_vectorizer(); inf.get_model_a_classifier()
        st.success("Model A: Loaded and ready.")
    except Exception as e:
        st.warning(f"Model A: Not loaded ({e}). Run `python src/model_a_train.py` first.")
    try:
        import inference as inf
        inf.get_model_b_vectorizer(); inf.get_model_b_ranker()
        st.success("Model B: Loaded and ready.")
    except Exception as e:
        st.warning(f"Model B: Not loaded ({e}). Run `python src/model_b_train.py` first.")




