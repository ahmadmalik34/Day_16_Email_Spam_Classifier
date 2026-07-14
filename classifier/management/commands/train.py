"""Train the spam classifier and persist the model + results bundle.

Run: `python manage.py train`

Builds the reproducible corpus, fits TF-IDF + LogisticRegression, prints the
honest scorecard (including the majority-class baseline that exposes the
accuracy paradox), and writes artifacts/model.joblib + artifacts/results.json.
"""
from django.core.management.base import BaseCommand

from classifier import ml


class Command(BaseCommand):
    help = 'Train the spam classifier and save artifacts.'

    def _row(self, name, m):
        return (f'{name:28}  {m["accuracy"]:6.3f}  {m["precision"]:6.3f}  '
                f'{m["recall"]:6.3f}  {m["f1"]:6.3f}')

    def handle(self, *args, **options):
        self.stdout.write('Building corpus + fitting TF-IDF + LogisticRegression…')
        r = ml.train_and_evaluate()

        b, d, f = r['baseline'], r['default'], r['best_f1']
        self.stdout.write(
            f"\nCorpus: {r['n_samples']} emails  ·  "
            f"{r['n_spam']} spam / {r['n_ham']} ham  ·  "
            f"spam rate {r['spam_rate']:.1%}  ·  vocab {r['vocab_size']}\n")

        header = f'{"model":28}  {"acc":>6}  {"prec":>6}  {"recall":>6}  {"F1":>6}'
        self.stdout.write(header)
        self.stdout.write('-' * len(header))
        self.stdout.write(self._row('Always-ham baseline', b))
        self.stdout.write(self._row('LogReg @ 0.50', d))
        self.stdout.write(self._row(f'LogReg @ {f["threshold"]:.2f} (F1-opt)', f))

        self.stdout.write(self.style.SUCCESS(
            f'\nBaseline is {b["accuracy"]:.1%} "accurate" but catches '
            f'{b["tp"]}/{b["tp"] + b["fn"]} spam.  '
            f'ROC-AUC {d["roc_auc"]:.3f}  ·  '
            f'recommended threshold {r["recommended_threshold"]:.2f}.'))
