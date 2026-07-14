"""Flat, editorial matplotlib figures for the spam-classifier dashboard.

Rendered headless (Agg), returned as base64 PNGs the template drops into
<img src>. Design rules match the Day 16 "dossier / dot-matrix report" theme:
warm ivory surface, near-black ink, crimson = spam, green = ham, amber for the
operating threshold. Flat fills, hairline grid, tabular type — no gradients, no
glow.
"""
from __future__ import annotations

import base64
import io

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ── Palette (matches app.css) ────────────────────────────────────────
INK = '#211f1a'
MUTED = '#8f897b'
GRID = '#e6dfd0'
SURFACE = '#fbf8f1'
CRIMSON = '#b23a2e'      # spam
CRIMSON_SOFT = '#e7c3bd'
GREEN = '#3a6b47'        # ham
GREEN_SOFT = '#c2d6c6'
AMBER = '#b07d1a'        # threshold marker

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.edgecolor': '#c9c0ac',
    'axes.linewidth': 0.9,
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.9,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE,
    'svg.fonttype': 'none',
})


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def _clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)


def confusion_chart(results) -> str:
    """The 2x2 that every other classification metric is built from."""
    d = results['default']
    m = np.array([[d['tn'], d['fp']], [d['fn'], d['tp']]])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    # Flat two-tone shading: correct cells (diagonal) green-tinted, errors crimson.
    face = np.array([[GREEN_SOFT, CRIMSON_SOFT], [CRIMSON_SOFT, GREEN_SOFT]])
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=face[i, j],
                                       edgecolor='#c9c0ac', lw=1.1))
            corner = ['TN', 'FP', 'FN', 'TP'][i * 2 + j]
            ax.text(j + 0.5, 1 - i + 0.62, str(m[i, j]), ha='center', va='center',
                    fontsize=25, fontweight='bold', color=INK)
            ax.text(j + 0.5, 1 - i + 0.26, corner, ha='center', va='center',
                    fontsize=11, color=MUTED, fontweight='bold')
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(['pred: ham', 'pred: spam'], color=INK)
    ax.set_yticks([1.5, 0.5]); ax.set_yticklabels(['actual: ham', 'actual: spam'], color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    ax.set_title(f"Confusion matrix @ threshold {d['threshold']:.2f}",
                 fontsize=12, color=INK, pad=12)
    return _b64(fig)


def roc_chart(results) -> str:
    fpr = np.array(results['roc']['fpr'])
    tpr = np.array(results['roc']['tpr'])
    auc = results['default']['roc_auc']
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.1, ls='--', label='random (AUC 0.50)')
    ax.plot(fpr, tpr, color=CRIMSON, lw=2.2, label=f'classifier (AUC {auc:.3f})')
    ax.fill_between(fpr, tpr, color=CRIMSON_SOFT, alpha=0.35)
    ax.set_xlabel('False positive rate  (ham flagged as spam)')
    ax.set_ylabel('True positive rate  (spam caught)')
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
    ax.legend(frameon=False, loc='lower right', fontsize=10)
    _clean(ax)
    return _b64(fig)


def pr_chart(results) -> str:
    prec = np.array(results['pr']['precision'])
    rec = np.array(results['pr']['recall'])
    base = results['spam_rate']
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.axhline(base, color=MUTED, lw=1.1, ls='--',
               label=f'no-skill (spam rate {base:.2f})')
    ax.plot(rec, prec, color=GREEN, lw=2.2, label='classifier')
    ax.set_xlabel('Recall  (share of spam caught)')
    ax.set_ylabel('Precision  (share of flags that are spam)')
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, loc='lower left', fontsize=10)
    _clean(ax)
    return _b64(fig)


def score_distribution(results) -> str:
    """Where ham and spam probabilities land — the picture that explains why a
    threshold is a *choice*, not a constant."""
    y = np.array(results['test']['y_true'])
    s = np.array(results['test']['scores'])
    thr = results['default']['threshold']
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    bins = np.linspace(0, 1, 26)
    ax.hist(s[y == 0], bins=bins, color=GREEN, alpha=0.62, label='actual ham', zorder=2)
    ax.hist(s[y == 1], bins=bins, color=CRIMSON, alpha=0.72, label='actual spam', zorder=3)
    ax.axvline(thr, color=AMBER, lw=2.0, ls='--', zorder=4,
               label=f'threshold {thr:.2f}')
    ax.set_xlabel('Predicted P(spam)')
    ax.set_ylabel('Emails')
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc='upper center', fontsize=10)
    ax.grid(axis='x', visible=False)
    _clean(ax)
    return _b64(fig)


def all_charts(results) -> dict:
    return {
        'confusion': confusion_chart(results),
        'roc': roc_chart(results),
        'pr': pr_chart(results),
        'distribution': score_distribution(results),
    }
