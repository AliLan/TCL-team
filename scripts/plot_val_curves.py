"""Plot validation AP and mTTA per epoch for the main runs (Fig. 3 of the report).

Reads results/experiments/<run>/eval_log.csv and writes results/fig3_val_curves.png.
Usage (from the repository root):  python scripts/plot_val_curves.py [--out PATH]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RUNS = [  # (folder, legend label, colour, line style)
    ('baseline_s0', '(1) Baseline', '#257de0', '-'),
    ('focal_s0', '(2) + Focal (A)', '#f47230', '-'),
    ('selfattn_s0', '(3) Self-attn, no $L_R$ (B)', '#00b894', '-'),
    ('focal_selfattn_s0', '(4) A + B', '#f2a600', '-'),
    ('no_rank_s0', 'w/o $L_R$ (control)', '#808080', '--'),
]


def read_eval_log(path):
    epochs, ap, mtta = [], [], []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            epochs.append(int(row['epoch']))
            ap.append(float(row['metric/ap']))
            mtta.append(float(row['metric/mtta']))
    return epochs, ap, mtta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', default=os.path.join('results', 'experiments'))
    parser.add_argument('--out', default=os.path.join('results', 'fig3_val_curves.png'))
    args = parser.parse_args()

    plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.5), sharex=True)
    for run, label, colour, style in RUNS:
        epochs, ap, mtta = read_eval_log(os.path.join(args.exp, run, 'eval_log.csv'))
        ax[0].plot(epochs, ap, style, color=colour, lw=1.3, label=label)
        ax[1].plot(epochs, mtta, style, color=colour, lw=1.3)
        best = max(range(len(ap)), key=ap.__getitem__)  # epoch selected on validation AP
        ax[0].plot(epochs[best], ap[best], 'o', ms=4, color=colour, mec='white', mew=0.8)
    for a, name in zip(ax, ['Val AP', 'Val mTTA (s)']):
        a.set_ylabel(name)
        a.grid(axis='y', color='#e5e5e5', lw=0.5)
    ax[1].set_xlabel('Epoch')
    ax[1].set_xticks(range(0, 20, 2))
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=3, fontsize=6, frameon=False,
               loc='upper center', handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.90))
    fig.savefig(args.out, dpi=300)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
