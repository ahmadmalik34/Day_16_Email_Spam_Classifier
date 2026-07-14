"""The machine-learning core — Day 16.

An email spam classifier that makes ONE point the checklist keeps circling back
to: **accuracy is a liar on imbalanced data.** Our corpus is ~17% spam, so a
model that predicts "ham" for every single email is already ~83% "accurate" —
and catches exactly zero spam. The honest scorecard is precision / recall / F1 /
ROC-AUC, plus the threshold you choose to trade one against the other.

Everything the Day 16 checklist asks for lives here:
  TfidfVectorizer -> LogisticRegression (solver, C, class_weight='balanced') ·
  confusion_matrix (TP/TN/FP/FN) · precision / recall / f1_score ·
  classification_report · roc_auc_score + roc_curve · precision_recall_curve ·
  threshold tuning via predict_proba (not just .predict) · a majority-class
  baseline to expose the accuracy paradox.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import joblib

ARTIFACTS = Path(__file__).resolve().parent.parent / 'artifacts'
MODEL_PATH = ARTIFACTS / 'model.joblib'
RESULTS_PATH = ARTIFACTS / 'results.json'

RANDOM_STATE = 42
# The production default we ship the classifier at (favours precision — we would
# rather let a little spam through than send a real email to the junk folder).
DEFAULT_THRESHOLD = 0.5


# ── Synthetic corpus ─────────────────────────────────────────────────
# A self-contained, reproducible spam/ham corpus so the project trains offline
# with no dataset download. Messages are assembled from templated fragments with
# deliberate vocabulary OVERLAP (ham can say "free", spam can sound calm), so the
# problem is learnable but not trivially separable — the model has to earn its
# precision and recall.

SPAM_OPENERS = [
    "CONGRATULATIONS", "URGENT", "Final notice", "Act now", "You have won",
    "Dear winner", "Limited time offer", "Exclusive deal", "Important",
    "Attention", "Claim your reward", "Your account has been selected",
]
SPAM_BODY = [
    "you have been selected to receive a free $1000 gift card",
    "click here to claim your prize before it expires tonight",
    "verify your account now or it will be suspended permanently",
    "cheap meds and viagra shipped discreetly to your door",
    "make $5000 a week working from home with zero experience",
    "your payment is pending, confirm your bank details to release funds",
    "you are pre-approved for a low interest loan, no credit check required",
    "wire transfer of USD 4.5 million awaits your urgent confirmation",
    "limited stock, buy now and get 90% off luxury watches",
    "you have an unclaimed lottery prize, send your info to claim",
    "increase your followers instantly, 100% guaranteed results",
    "risk free investment doubles your bitcoin in 24 hours",
    "your parcel could not be delivered, pay the fee to reschedule",
    "hot singles in your area are waiting to meet you tonight",
    "reset your password immediately by following this secure link",
]
SPAM_CTA = [
    "Click the link below.", "Reply STOP to unsubscribe.",
    "Offer ends at midnight!", "Don't miss out!!!", "Act fast, limited slots.",
    "Call now: 1-800-555-0199.", "Visit http://bit.ly/win-now",
    "100% FREE. No catch.", "Send your details to claim.",
]

HAM_OPENERS = [
    "Hi", "Hey", "Hello", "Good morning", "Thanks", "Quick question",
    "Following up", "FYI", "Just checking in", "Morning all", "Hi team",
]
HAM_BODY = [
    "can we move our meeting to 3pm tomorrow instead of the morning",
    "i've attached the quarterly report for your review before friday",
    "thanks for sending the invoice, i'll process the payment this week",
    "are you free to grab lunch after the standup on thursday",
    "the deployment went out last night, staging looks stable so far",
    "please find the updated project timeline in the shared drive",
    "great work on the presentation, the client was really impressed",
    "let me know if you need anything else for the onboarding docs",
    "the pull request is ready for review whenever you get a chance",
    "reminder that the team retro is scheduled for monday at 10am",
    "i ran the numbers and the churn rate dropped two points last month",
    "could you double check the figures in the second tab of the sheet",
    "happy to help with the migration, ping me when you start",
    "the venue is booked for the offsite, details to follow shortly",
    "feel free to reach out if the requirements are unclear",
]
HAM_CTA = [
    "Let me know your thoughts.", "Talk soon.", "Best, Alex.",
    "Cheers.", "See you then.", "No rush on this.",
    "Appreciate it.", "Thanks again.", "Have a good weekend.",
]

# A few openers/closers that BOTH classes use — shared vocabulary blurs the
# boundary so the model can't win on one keyword.
SHARED_OPENERS = ["Hi", "Hello", "Hi there", "Notice", "Update"]
LABEL_NOISE = 0.02   # ~2% of messages are mislabelled, like any real corpus


def _assemble(rng, own_bodies, other_bodies, opener_pool, cta_pool,
              own_p: float, other_p: float):
    """Build one message from MIXED signals.

    A message is two body sentences, each drawn from its own class pool with
    prob `own_p` and from the *other* class with prob `other_p`. So a spam email
    can accidentally read hammy (and vice-versa) — overlapping distributions,
    exactly what forces a real precision/recall trade-off instead of a clean
    separating keyword.
    """
    opener = rng.choice(opener_pool if rng.random() < 0.75 else SHARED_OPENERS)
    parts = [opener + ","]
    for _ in range(2):
        pool = own_bodies if rng.random() < own_p / (own_p + other_p) else other_bodies
        parts.append(rng.choice(pool) + ".")
    if rng.random() < 0.75:
        # CTA drawn mostly from own class, occasionally the other's.
        parts.append(rng.choice(cta_pool if rng.random() < 0.8
                                else (HAM_CTA if cta_pool is SPAM_CTA else SPAM_CTA)))
    return " ".join(parts)


def build_corpus(n_ham: int = 760, n_spam: int = 160) -> tuple[list[str], np.ndarray]:
    """Reproducible, imbalanced, deliberately-noisy spam/ham corpus (~17% spam)."""
    rng = random.Random(RANDOM_STATE)
    texts, labels = [], []
    for _ in range(n_ham):
        texts.append(_assemble(rng, HAM_BODY, SPAM_BODY, HAM_OPENERS, HAM_CTA,
                               own_p=0.88, other_p=0.12))
        labels.append(0)
    for _ in range(n_spam):
        texts.append(_assemble(rng, SPAM_BODY, HAM_BODY, SPAM_OPENERS, SPAM_CTA,
                               own_p=0.80, other_p=0.20))
        labels.append(1)
    # Light label noise — mislabel a few messages, as real inboxes do.
    for i in range(len(labels)):
        if rng.random() < LABEL_NOISE:
            labels[i] = 1 - labels[i]
    idx = list(range(len(texts)))
    rng.shuffle(idx)
    return [texts[i] for i in idx], np.array([labels[i] for i in idx])


# ── Metrics helpers ──────────────────────────────────────────────────
def _confusion(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)}


def _metrics_at(y_true, scores, threshold: float) -> dict:
    y_pred = (scores >= threshold).astype(int)
    cm = _confusion(y_true, y_pred)
    return {
        'threshold': float(threshold),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        **cm,
    }


# ── Train + evaluate ─────────────────────────────────────────────────
def train_and_evaluate() -> dict:
    """Fit the TF-IDF + LogisticRegression spam classifier, score it honestly
    on a held-out set, tune the threshold, and persist everything the dashboard
    needs."""
    texts, y = build_corpus()

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)

    # TF-IDF turns raw text into a sparse matrix of term-importance weights;
    # LogisticRegression is a linear model whose coefficients are directly
    # readable as "how spammy is this word". class_weight='balanced' up-weights
    # the rare spam class so the loss can't be minimised by ignoring it.
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english',
                                  ngram_range=(1, 2), min_df=4, sublinear_tf=True)),
        ('clf', LogisticRegression(C=4.0, class_weight='balanced',
                                   max_iter=1000, solver='liblinear')),
    ])
    pipe.fit(X_tr, y_tr)

    # predict_proba gives P(spam); .predict would hard-wire threshold 0.5 and
    # hide the single most important production lever — so we keep the scores.
    scores = pipe.predict_proba(X_te)[:, 1]

    # ── The accuracy paradox, quantified ─────────────────────────────
    # A "model" that always predicts the majority class (ham) on this imbalanced
    # test set. Its accuracy looks respectable; it catches zero spam.
    spam_rate = float(y.mean())
    baseline = {
        'accuracy': float((y_te == 0).mean()),
        'precision': 0.0, 'recall': 0.0, 'f1': 0.0,
        'tp': 0, 'fn': int((y_te == 1).sum()),
        'tn': int((y_te == 0).sum()), 'fp': 0,
    }

    default = _metrics_at(y_te, scores, DEFAULT_THRESHOLD)
    default['roc_auc'] = float(roc_auc_score(y_te, scores))

    # ── Threshold tuning ─────────────────────────────────────────────
    # Sweep every threshold and pick the F1-optimal one (best precision/recall
    # balance). We also expose a high-precision operating point: the highest
    # threshold that still catches >= 85% of spam, for teams that fear false
    # positives (a real email in the junk folder) more than missed spam.
    grid = np.linspace(0.05, 0.95, 181)
    swept = [_metrics_at(y_te, scores, t) for t in grid]
    best_f1 = max(swept, key=lambda m: m['f1'])
    hi_precision = min(
        (m for m in swept if m['recall'] >= 0.85),
        key=lambda m: (m['recall'] < 0.85, -m['precision']), default=best_f1)

    # ROC + PR curves for the figures.
    fpr, tpr, _ = roc_curve(y_te, scores)
    prec, rec, _ = precision_recall_curve(y_te, scores)

    # Most spam-indicative / ham-indicative tokens, straight from the linear
    # model's coefficients (the readability payoff of Logistic Regression).
    vocab = np.array(pipe.named_steps['tfidf'].get_feature_names_out())
    coef = pipe.named_steps['clf'].coef_[0]
    top_spam_idx = np.argsort(coef)[-12:][::-1]
    top_ham_idx = np.argsort(coef)[:12]
    tokens = {
        'spam': [{'token': vocab[i], 'weight': float(coef[i])} for i in top_spam_idx],
        'ham': [{'token': vocab[i], 'weight': float(coef[i])} for i in top_ham_idx],
    }

    results = {
        'n_samples': int(len(texts)),
        'n_train': int(len(X_tr)),
        'n_test': int(len(X_te)),
        'n_test_spam': int((y_te == 1).sum()),
        'n_test_ham': int((y_te == 0).sum()),
        'n_spam': int(y.sum()),
        'n_ham': int((y == 0).sum()),
        'spam_rate': spam_rate,
        'spam_rate_pct': round(spam_rate * 100, 1),
        'baseline_acc_pct': round(baseline['accuracy'] * 100, 1),
        'default_acc_pct': round(default['accuracy'] * 100, 1),
        'vocab_size': int(len(vocab)),
        'baseline': baseline,
        'default': default,
        'best_f1': best_f1,
        'hi_precision': hi_precision,
        'recommended_threshold': best_f1['threshold'],
        'tokens': tokens,
        # For the client-side interactive threshold slider: the held-out test
        # set's true labels + spam scores. JS recomputes the confusion matrix
        # and precision/recall/F1 live as you drag the threshold.
        'test': {
            'y_true': [int(v) for v in y_te],
            'scores': [round(float(s), 4) for s in scores],
        },
        'roc': {'fpr': [float(v) for v in fpr], 'tpr': [float(v) for v in tpr]},
        'pr': {'precision': [float(v) for v in prec], 'recall': [float(v) for v in rec]},
    }

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({'pipeline': pipe, 'threshold': DEFAULT_THRESHOLD}, MODEL_PATH)
    RESULTS_PATH.write_text(json.dumps(results), encoding='utf-8')
    return results


# ── Inference (used by the /classify endpoint) ───────────────────────
def load_results() -> dict | None:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
    return None


def classify_text(text: str, threshold: float | None = None) -> dict:
    """Score one email: P(spam), verdict at the chosen threshold, and the tokens
    in THIS message that pushed the decision each way."""
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle['pipeline']
    thr = bundle['threshold'] if threshold is None else float(threshold)

    prob = float(pipe.predict_proba([text])[0, 1])

    # Per-message token contributions = tfidf weight (this doc) × model coef.
    tfidf = pipe.named_steps['tfidf']
    clf = pipe.named_steps['clf']
    vec = tfidf.transform([text])
    vocab = tfidf.get_feature_names_out()
    coef = clf.coef_[0]
    contrib = []
    vec = vec.tocoo()
    for j, v in zip(vec.col, vec.data):
        contrib.append({'token': str(vocab[j]), 'contribution': float(v * coef[j])})
    contrib.sort(key=lambda c: c['contribution'], reverse=True)
    spam_pull = [c for c in contrib if c['contribution'] > 0][:6]
    ham_pull = [c for c in contrib if c['contribution'] < 0][:6]

    return {
        'probability': prob,
        'threshold': thr,
        'label': 'spam' if prob >= thr else 'ham',
        'spam_tokens': spam_pull,
        'ham_tokens': ham_pull,
    }


# Sample emails for the "try it" panel (kept out in the open so tests + template
# can share them). Mix of obvious + subtle to show the probability, not a coin
# flip.
SAMPLE_EMAILS = [
    ("Spam · lottery",
     "CONGRATULATIONS, you have been selected to receive a free $1000 gift card. "
     "Click the link below to claim your prize before it expires tonight!!!"),
    ("Spam · phishing",
     "URGENT, verify your account now or it will be suspended permanently. "
     "Reset your password immediately by following this secure link."),
    ("Ham · work",
     "Hi team, i've attached the quarterly report for your review before friday. "
     "Let me know your thoughts. Best, Alex."),
    ("Ham · casual",
     "Hey, are you free to grab lunch after the standup on thursday? "
     "No rush on this. Cheers."),
    ("Subtle · borderline",
     "Hello, feel free to claim your free seat at our team offsite, "
     "details to follow shortly. Offer ends at midnight!"),
]
