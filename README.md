# Intelligent Reading Comprehension & Quiz Generation System

A machine learning system for automated quiz generation and answer verification built on the RACE reading comprehension dataset. Given a passage, the system identifies correct answers from multiple-choice options generates plausible distractors, and produces graduated hints — using Logistic Regression, SVM, Naive Bayes K-Means, Label Propagation, and Word2Vec with a four-screen Streamlit interface.

---

## Setup

### 1. Clone & install

```bash
git clone https://github.com/your-username/race-quiz-engine
cd race-quiz-engine
pip install -r requirements.txt
```

### 2. Download the dataset

> The RACE dataset is **not** included in this repo. Download it from Kaggle and place it manually.

```bash
mkdir -p data/raw
# Download: https://www.kaggle.com/datasets/ankitdhiman7/race-dataset
# Place the CSV at: data/raw/race_dataset.csv
```

Then create the train/val/test splits:

```bash
python src/prepare_dataset.py
# Produces: data/processed/train.csv  val.csv  test.csv  (80/10/10 stratified split)
```

---

## Training

| Command | Description |
|---|---|
| `python src/train_all.py --mode sample --sample-size 10000` | Quick run (~2–3 min) |
| `python src/train_all.py --mode full` | Full training (~30–60 min) |
| `python src/train_all.py --mode full --skip-heavy` | Skip K-Means, Label Propagation, Word2Vec |
| `python src/train_all.py --mode full --force-retrain` | Ignore existing checkpoints |

Checkpoints are reused automatically on subsequent runs unless `--force-retrain` is passed.

For Kaggle/Colab: open `notebooks/train_full_kaggle.ipynb`.

---

## Run the UI

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501`. The app has four screens: quiz generation from a pasted article, answer verification, hint display, and a metrics dashboard.

---

## Tests

```bash
python -m pytest tests/ -v
```

---

## Model Design

### Model A — Answer Verification

Each RACE question has 4 options. Every row is expanded into 4 binary-labelled rows (label = 1 if correct, 0 otherwise), giving ~25% positives. All classifiers use `class_weight="balanced"`.

**Why macro F1, not accuracy:** a naive "always wrong" baseline achieves 75% accuracy on the imbalanced classes. Macro F1 is the primary metric; question-level accuracy (did the model pick the right option out of 4?) is reported separately.

Features: TF-IDF (max 10k features, unigrams + bigrams), cosine similarity scalars (article–option, question–option, article–question), and five handcrafted lexical features (option length, Jaccard overlaps, question wh-type, answer position in article). One-hot encoding over a 5k-token vocab is also trained as the assignment-specified baseline.

| Model | Type | Purpose |
|---|---|---|
| Logistic Regression (one-hot) | Supervised | Assignment-specified baseline |
| Logistic Regression (TF-IDF + cosine + lexical) | Supervised | Primary classifier |
| SVM via SGDClassifier | Supervised | Fast linear alternative |
| Soft-vote Ensemble (LR + SVM) | Ensemble | Best inference model |
| Naive Bayes | Supervised | Question-type classification |
| K-Means (k = 4, 8, 16) | Unsupervised | Clustering diagnostics |
| Label Propagation | Semi-supervised | Semi-supervised labeling experiment |

### Model B — Distractor & Hint Generation

Candidate phrases are extracted from the article and scored by a Logistic Regression ranker trained on human-authored wrong options (positive) vs. extracted candidates (negative, with the correct answer as a hard negative). Word2Vec nearest-neighbours expand the candidate pool when available, with a frequency-based fallback otherwise. A separate hint scorer ranks article sentences from general to specific for graduated hint delivery.

---

## Project Structure

```
race-quiz-engine/
├── data/
│   ├── raw/              # Place race_dataset.csv here (not tracked)
│   ├── processed/        # Auto-generated splits (not tracked)
│   └── sample/           # 50-row sample for quick demos
├── models/               # Saved .pkl artifacts (not tracked)
├── outputs/evaluation/   # Metrics JSON + predictions CSV
├── src/
│   ├── prepare_dataset.py
│   ├── preprocessing.py
│   ├── model_a_train.py
│   ├── model_b_train.py
│   ├── model_b_features.py
│   ├── train_all.py
│   ├── inference.py
│   └── evaluate.py
├── ui/
│   └── app.py
├── notebooks/
│   ├── EDA.ipynb
│   ├── experiments.ipynb
│   └── train_full_kaggle.ipynb
├── tests/
│   └── test_inference.py
├── report/
│   └── final_report_v2.docx
├── requirements.txt
└── README.md
```

---

## Outputs

Saved to `outputs/evaluation/` after training:

- `model_a_metrics.json` — option accuracy, macro F1, confusion matrix, question-level accuracy, clustering silhouette & purity
- `model_b_metrics.json` — distractor ranker accuracy, validity rate, uniqueness rate, hint precision@K
- `model_a_predictions.csv` — per-question predictions for diagnostic review

The Streamlit dashboard (screen 4) loads these files and renders all metrics.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Kaggle download fails | Set `KAGGLE_USERNAME` and `KAGGLE_KEY` env vars, or download manually from the link above |
| Word2Vec missing at inference | Run full training, or pass `--skip-heavy` — frequency fallback activates automatically |
| Memory error during full training | Use `--mode sample --sample-size 10000` first to verify the pipeline |
| Streamlit import error | Run `pip install -r requirements.txt` again |

---

## License

MIT