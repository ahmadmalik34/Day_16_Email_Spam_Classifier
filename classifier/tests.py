"""Tests for the Email Spam Classifier.

Kept fast + offline: they exercise the corpus builder, the metric helpers and
the Django endpoints WITHOUT training a full model (that path is verified by
`python manage.py train`).
"""
import numpy as np
from django.test import TestCase

from . import ml


class CorpusTests(TestCase):
    def test_corpus_is_imbalanced_and_reproducible(self):
        t1, y1 = ml.build_corpus()
        t2, y2 = ml.build_corpus()
        self.assertEqual(len(t1), len(y1))
        self.assertEqual(t1, t2)                 # seeded → reproducible
        self.assertTrue(np.array_equal(y1, y2))
        self.assertLess(y1.mean(), 0.3)          # spam is the minority class
        self.assertGreater(y1.mean(), 0.05)

    def test_both_classes_present(self):
        _, y = ml.build_corpus()
        self.assertIn(0, y)
        self.assertIn(1, y)


class MetricsTests(TestCase):
    def test_confusion_counts(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 1])
        cm = ml._confusion(y_true, y_pred)
        self.assertEqual(cm, {'tp': 1, 'fn': 1, 'tn': 1, 'fp': 1})

    def test_metrics_at_threshold_moves_recall(self):
        y_true = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.4, 0.3, 0.1])
        lo = ml._metrics_at(y_true, scores, 0.35)   # catches both spam
        hi = ml._metrics_at(y_true, scores, 0.5)    # misses the 0.4 spam
        self.assertEqual(lo['recall'], 1.0)
        self.assertLess(hi['recall'], lo['recall'])

    def test_perfect_separation_scores_one(self):
        y_true = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        m = ml._metrics_at(y_true, scores, 0.5)
        self.assertEqual((m['precision'], m['recall'], m['f1']), (1.0, 1.0, 1.0))


class EndpointTests(TestCase):
    def test_dashboard_renders_untrained(self):
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)

    def test_classify_rejects_empty_text(self):
        # Empty body → 400 (if a model is present) or 409 (train-me-first);
        # either way it must not 200 on empty input.
        res = self.client.post('/classify/', {'text': '   '},
                               content_type='application/json')
        self.assertIn(res.status_code, (400, 409))
        self.assertIn('error', res.json())
