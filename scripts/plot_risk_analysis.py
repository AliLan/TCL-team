"""Risk-curve analysis from the saved per-clip test scores (no torch needed).

Writes results/fig_risk_curves.png:
  (a) mean predicted risk per frame for positive and negative test clips,
  (b) three baseline test clips: an early correct alarm, a missed accident and a false alarm,
and results/fig_attn_entropy.png: Track B attention entropy per training epoch
(from results/experiments/<run>/attn_entropy.csv, copied from the training logs).
Usage (from the repository root): python scripts/plot_risk_analysis.py
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXP = os.path.join('results', 'experiments')
TOA, TH = 90, 0.5
EXAMPLES = [('positive', '000609', 'positive 000609: early alarm', '#222222'),
            ('positive', '000554', 'positive 000554: missed', '#e24d8b'),
            ('negative', '000967', 'negative 000967: false alarm', '#9c9c9c')]


def load(run):
    z = np.load(os.path.join(EXP, run, 'test_best.npz'), allow_pickle=False)
    return z['video_ids'], z['labels'].astype(bool), z['probs']


def main():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    frames = np.arange(100)
    for run, lab, c in [('baseline_s0', '(1) Baseline', '#257de0'), ('focal_s0', '(2) + Focal (A)', '#f47230'),
                        ('selfattn_s0', '(3) Track B', '#00b894')]:
        _, L, P = load(run)
        ax[0].plot(frames, P[L].mean(0), '-', color=c, lw=1.3, label=f'{lab}, positive')
        ax[0].plot(frames, P[~L].mean(0), '--', color=c, lw=1.1, label=f'{lab}, negative')
    ax[0].set_ylabel('Mean risk $r_t$'); ax[0].set_title('(a) Mean risk per frame, 466 test clips', fontsize=7.5)
    ax[0].legend(fontsize=6, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.25), columnspacing=0.8, handlelength=1.8)
    ids, L, P = load('baseline_s0')
    for cls, vid, lab, c in EXAMPLES:
        i = np.where((ids == vid) & (L == (cls == 'positive')))[0][0]
        ax[1].plot(frames, P[i], color=c, lw=1.3, label=lab)
    ax[1].axhline(TH, color='#bbbbbb', lw=0.7, ls=':')
    ax[1].text(64, TH - 0.06, f'threshold {TH}', fontsize=6, color='#777777')
    ax[1].set_title('(b) Baseline risk on three test clips', fontsize=7.5)
    ax[1].legend(fontsize=6, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.25), columnspacing=0.8)
    for a in ax:
        a.axvline(TOA, color='#c0392b', lw=0.8, ls='--')
        a.text(TOA - 1, 1.02, 'accident', fontsize=6, color='#c0392b', ha='right')
        a.set_xlabel('Frame (20 fps)'); a.set_xlim(0, 99); a.set_ylim(0, 1.08)
        a.grid(color='#eeeeee', lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join('results', 'fig_risk_curves.png'), dpi=300)

    fig, a = plt.subplots(figsize=(3.45, 1.7))
    for run, lab, c in [('selfattn_s0', '(3) Track B', '#00b894'), ('focal_selfattn_s0', '(4) A + B', '#f2a600')]:
        with open(os.path.join(EXP, run, 'attn_entropy.csv'), newline='') as f:
            rows = list(csv.DictReader(f))
        a.plot([int(r['epoch']) for r in rows], [float(r['obj_self_attn_entropy_nats']) for r in rows],
               color=c, lw=1.3, label=lab)
    a.set_xlabel('Epoch'); a.set_ylabel('Entropy (nats)'); a.set_xticks(range(0, 20, 2))
    a.grid(axis='y', color='#eeeeee', lw=0.5); a.legend(fontsize=6.5, frameon=False)
    a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join('results', 'fig_attn_entropy.png'), dpi=300)
    print('wrote results/fig_risk_curves.png and results/fig_attn_entropy.png')


if __name__ == '__main__':
    main()
