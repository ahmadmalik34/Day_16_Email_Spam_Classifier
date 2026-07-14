# Day 16 · Email Spam Classifier 📊

**Logistic Regression & Classification Metrics.** A spam detector that exists to
make one point the whole day circles back to: **accuracy lies on imbalanced
data.** The corpus is ~19% spam, so a model that labels *every* email "ham" is
already **80.9% accurate** — and catches **zero** spam. The honest scorecard is
precision / recall / F1 / ROC-AUC, plus the single production lever nobody shows
you: the **decision threshold**. The whole study is wrapped in a Django app
("Spam Desk") with a live metrics dashboard, matplotlib figures, an interactive
threshold tuner, and a `/classify/` endpoint.

> Phase 2 · the Data Science track — the first *classification* build, and the
> day "95% accuracy" stops sounding impressive and starts sounding suspicious.

## What this project demonstrates (the Day 16 checklist)

| Concept | Where to look |
|---------|---------------|
| `TfidfVectorizer` (1–2 grams, stop words, `sublinear_tf`) | [`classifier/ml.py`](classifier/ml.py) |
| `LogisticRegression` — `solver`, `C`, `class_weight='balanced'` | `classifier/ml.py` |
| `confusion_matrix` → TP / TN / FP / FN | `classifier/ml.py` (`_confusion`) |
| `precision_score`, `recall_score`, `f1_score` | `classifier/ml.py` (`_metrics_at`) |
| `roc_auc_score`, `roc_curve` | `classifier/ml.py`, `classifier/charts.py` |
| `precision_recall_curve` (for imbalanced data) | `classifier/ml.py`, `classifier/charts.py` |
| **Threshold tuning** — `predict_proba`, not just `.predict` | `classifier/ml.py`, `app.js` (live) |
| Imbalanced classes + the **accuracy paradox** baseline | `classifier/ml.py` |
| Reading a linear model's coefficients as spam/ham "weights" | `classifier/ml.py`, dashboard |

## The result (honest numbers, `random_state=42`)

A reproducible **920-email** corpus (175 spam / 745 ham, **19% spam**), a
leak-free 75/25 split (690 train / 230 test), TF-IDF → LogisticRegression:

| "Model" | Accuracy | Precision | Recall | F1 | Spam caught |
|---------|:--------:|:---------:|:------:|:--:|:-----------:|
| Always-ham baseline | **80.9%** | — | 0.00 | 0.00 | **0 / 44** |
| LogReg @ threshold 0.50 | 90.0% | 0.67 | 0.93 | 0.78 | 41 / 44 |
| **LogReg @ 0.75 (F1-optimal)** | **96.5%** | **0.93** | **0.89** | **0.91** | 39 / 44 |

**ROC-AUC 0.955.** The baseline's 80.9% "accuracy" is worthless — it never
catches a single spam. And notice the threshold: at 0.50 the model is
recall-hungry (catches 41/44 spam but junks **20 real emails**); nudge it to
0.75 and false positives collapse **20 → 3** while recall barely moves. Same
model, same data — a different *decision threshold*.

## Three lessons the code encodes

1. **Accuracy is the wrong metric under imbalance.** With 19% spam, "always
   predict ham" scores 80.9%. Precision/recall/F1 expose that it's useless. The
   baseline is computed explicitly in `ml.py` so the paradox is measured, not
   asserted.
2. **The threshold is a business decision, not a constant.** `.predict()`
   hard-wires 0.50. `predict_proba()` hands you the dial: lower it to catch more
   spam (recall ↑, precision ↓), raise it to stop junking real mail
   (precision ↑, recall ↓). The dashboard's slider recomputes the confusion
   matrix live on the held-out set so you can *feel* the trade-off.
3. **A linear model is readable.** LogisticRegression's coefficients are literal
   spam/ham word weights (`won`, `urgent`, `claim`, `account` push spam;
   `thanks`, `fyi`, `hi team` pull ham) — and per-message contributions explain
   any single verdict.

## Endpoints

| Method | URL | Purpose |
|--------|-----|---------|
| `GET`  | `/` | the dashboard (scorecards + threshold tuner + 4 figures + classify) |
| `POST` | `/classify/` | JSON `{"text": "...", "threshold"?: 0.5}` → P(spam) + verdict + tokens |

```bash
# Classify an email from the command line
curl -X POST http://127.0.0.1:8000/classify/ -H "Content-Type: application/json" \
  -d '{"text":"CONGRATULATIONS you won a free $1000 gift card, click to claim now!","threshold":0.5}'
# → {"probability": 0.95, "label": "spam", "spam_tokens": [...], "ham_tokens": [...]}
```

## The front end — "Spam Desk"

A server-rendered dashboard (charts are inline matplotlib PNGs) plus an
interactive threshold tuner and a live classify box. The theme is a flat
**"dossier / dot-matrix triage report"** style — warm ivory paper, **monospace
display headings**, crimson = spam / green = ham / amber = threshold, dashed
"perforation" rules and outlined rubber-stamp verdicts. **No gradients, no glow,
no glass** — deliberately distinct from Day 12 (warm-paper serif), Day 13 (dark
vault), Day 14 (cool showroom) and Day 15 (neutral lab, violet grotesk).

## Run it

```bash
cd Day_16_Email_Spam_Classifier

# 1. virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS/Linux

# 2. dependencies (Django + scikit-learn + matplotlib)
pip install -r requirements.txt

# 3. base tables + train the classifier (fully offline — builds its own corpus)
python manage.py migrate
python manage.py train           # fits TF-IDF + LogReg, writes artifacts/

# 4. run
python manage.py runserver
```

- Dashboard → <http://127.0.0.1:8000/>
- Classify API → `POST http://127.0.0.1:8000/classify/`

### Tests

```bash
python manage.py test
```

7 tests cover the corpus builder (imbalance + reproducibility), the confusion /
threshold-metric helpers, and the endpoints — kept **fast + offline** (they
don't train a full model; that path is exercised by `manage.py train`).

## Project layout

```
config/               Django project — settings, urls
classifier/
  ml.py               corpus builder, TF-IDF + LogReg, confusion/threshold
                      metrics, ROC/PR curves, joblib persistence, classify_text()
  charts.py           flat matplotlib figures (confusion / ROC / PR / score dist)
  views.py            dashboard (cached charts) + /classify/ JSON endpoint
  tests.py            7 offline unit + endpoint tests
  templates/classifier/index.html   (Spam Desk dashboard)
  static/classifier/  app.css (dossier theme) · app.js (threshold tuner + classify)
  management/commands/train.py      python manage.py train
artifacts/            model.joblib + results.json  (created by `train`)
```

---
*Part of the [50-Day Django × Data Science Roadmap](../roadmap.html) · Day 16 —
Logistic Regression & Classification Metrics.*
