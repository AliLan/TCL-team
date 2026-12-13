"""Test-set analysis from the saved per-clip scores (results/experiments/<run>/test_best.npz).

1. Re-implements the official TAAMetrics (taa/util/metrics.py) in vectorized numpy and checks it
   against test_best.json of every run.
2. Paired bootstrap over the 466 test clips: 95% intervals for AP / mTTA of each run and for the
   difference to the seed-0 baseline (the same resampled clips are used for every run).
3. Saves precision-recall and TTA-recall curves (results/fig_pr_tta.png).

No torch needed. Usage (from the repository root):
    python scripts/analyze_test_scores.py [--boot 2000] [--seed 0]
"""
import argparse
import json
import os

import numpy as np

EXP = os.path.join('results', 'experiments')
RUNS = ['baseline_s0', 'baseline_s1', 'focal_s0', 'selfattn_s0', 'focal_selfattn_s0',
        'no_rank_s0', 'no_backbone_s0', 'no_neck_s0']
TOA, T, FPS = 90, 100, 20.0  # DAD: accident at frame 90 of 100, 20 fps


def per_threshold_counts(labels, probs):
    """Per clip and threshold: flagged (any scored frame >= th) and, for positives, first alarm frame."""
    labels = labels.astype(bool)
    scored = [p[:TOA] if l else p for p, l in zip(probs, labels)]
    min_pred = min(float(s.min()) for s in scored)
    ths = np.arange(max(min_pred, 0.0), 1.0, 0.001)
    flagged = np.stack([s.max() >= ths for s in scored])                    # (N, K)
    first = np.zeros((len(labels), len(ths)))
    for i in np.where(labels)[0]:
        cm = np.maximum.accumulate(probs[i, :TOA])
        idx = np.searchsorted(cm, ths, side='left')                         # first frame with cummax >= th
        first[i] = np.where(idx < TOA, idx, 0)
    return ths, flagged, first, labels


def curve_from_sums(tp, tpfp, time_sum, n_pos):
    """Official AP / mTTA / TTA@R80 / P@R80 from per-threshold sums (one resample)."""
    valid = (tpfp > 0) & (tp > 0)
    P = np.zeros(len(tp)); R = np.zeros(len(tp)); Tm = np.zeros(len(tp))
    k = valid.sum()
    P[:k] = tp[valid] / tpfp[valid]
    R[:k] = tp[valid] / n_pos
    Tm[:k] = 1 - time_sum[valid] / tp[valid]
    order = np.argsort(R, kind='stable')
    P, R, Tm = P[order], R[order], Tm[order]
    _, rep = np.unique(R, return_index=True)
    rep = rep[1:]
    if len(rep) == 0:
        return dict(ap=0.0, mtta=0.0, tta_r80=0.0, p_r80=0.0), (np.zeros(1), np.zeros(1), np.zeros(1))
    nT = np.zeros(len(rep)); nP = np.zeros(len(rep))
    for i in range(len(rep) - 1):
        nT[i] = Tm[rep[i]:rep[i + 1]].max()
        nP[i] = P[rep[i]:rep[i + 1]].max()
    nT[-1] = Tm[rep[-1]]; nP[-1] = P[rep[-1]]
    nR = R[rep]
    ap = nP[0] * nR[0] + np.sum((nP[:-1] + nP[1:]) * np.diff(nR) / 2)
    secs = T / FPS
    hit = np.where(nR >= 0.8)[0]
    p80 = nP[hit[0]] if len(hit) else 0.0
    tta80 = nT[np.argmin(np.abs(nR - 0.8))] * secs
    return dict(ap=float(ap), mtta=float(nT.mean() * secs), tta_r80=float(tta80), p_r80=float(p80)), (nR, nP, nT * secs)


def evaluate(ths, flagged, first, labels, w=None):
    w = np.ones(len(labels)) if w is None else w
    pos = labels.astype(float) * w
    tp = pos @ flagged
    tpfp = w @ flagged
    time_sum = pos @ (flagged * first / TOA)
    return curve_from_sums(tp, tpfp, time_sum, pos.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results')
    a = ap.parse_args()

    data, point, curves = {}, {}, {}
    ids0 = None
    for run in RUNS:
        z = np.load(os.path.join(EXP, run, 'test_best.npz'), allow_pickle=False)
        keys = np.array([('p/' if l else 'n/') + v for v, l in zip(z['video_ids'], z['labels'])])
        order = np.argsort(keys)  # align clips across runs
        if ids0 is None:
            ids0 = keys[order]
        assert (keys[order] == ids0).all(), run
        labels, probs = z['labels'][order], z['probs'][order].astype(np.float64)
        data[run] = per_threshold_counts(labels, probs)
        point[run], curves[run] = evaluate(*data[run])
        ref = json.load(open(os.path.join(EXP, run, 'test_best.json')))
        print(f"{run:18s} AP {point[run]['ap']:.4f} (json {ref['ap']:.4f})  "
              f"mTTA {point[run]['mtta']:.3f} (json {ref['mtta']:.3f})  "
              f"TTA@R80 {point[run]['tta_r80']:.3f} (json {ref['tta_r80']:.3f})  P@R80 {point[run]['p_r80']:.3f}")

    labels = data[RUNS[0]][3]
    rng = np.random.default_rng(a.seed)
    pos_idx, neg_idx = np.where(labels)[0], np.where(~labels)[0]
    boots = {r: [] for r in RUNS}
    for _ in range(a.boot):
        # stratified: keep 165 positives and 301 negatives in every resample
        w = np.zeros(len(labels))
        np.add.at(w, rng.choice(pos_idx, len(pos_idx)), 1)
        np.add.at(w, rng.choice(neg_idx, len(neg_idx)), 1)
        for r in RUNS:
            m, _ = evaluate(*data[r], w=w)
            boots[r].append((m['ap'], m['mtta']))
    rows = []
    base = np.array(boots['baseline_s0'])
    ctrl = np.array(boots['no_rank_s0'])  # control for Track B
    for r in RUNS:
        b = np.array(boots[r])
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        d = b - base
        dlo, dhi = np.percentile(d, [2.5, 97.5], axis=0)
        rows.append(dict(run=r, ap=point[r]['ap'], ap_lo=lo[0], ap_hi=hi[0], mtta=point[r]['mtta'],
                         mtta_lo=lo[1], mtta_hi=hi[1], p_r80=point[r]['p_r80'], tta_r80=point[r]['tta_r80'],
                         dap=point[r]['ap'] - point['baseline_s0']['ap'], dap_lo=dlo[0], dap_hi=dhi[0],
                         dmtta=point[r]['mtta'] - point['baseline_s0']['mtta'], dmtta_lo=dlo[1], dmtta_hi=dhi[1]))
        dc = np.percentile(b[:, 0] - ctrl[:, 0], [2.5, 97.5])
        rows[-1].update(dap_ctrl=point[r]['ap'] - point['no_rank_s0']['ap'], dap_ctrl_lo=dc[0], dap_ctrl_hi=dc[1])
    with open(os.path.join(a.out, 'bootstrap_ci.json'), 'w') as f:
        json.dump(dict(n_boot=a.boot, seed=a.seed, rows=rows), f, indent=2)
    for x in rows:
        print(f"{x['run']:18s} AP {x['ap']:.3f} [{x['ap_lo']:.3f},{x['ap_hi']:.3f}]  dAP {x['dap']:+.3f} "
              f"[{x['dap_lo']:+.3f},{x['dap_hi']:+.3f}]  mTTA {x['mtta']:.2f} [{x['mtta_lo']:.2f},{x['mtta_hi']:.2f}] "
              f"dmTTA {x['dmtta']:+.2f} [{x['dmtta_lo']:+.2f},{x['dmtta_hi']:+.2f}]  vs ctrl {x['dap_ctrl']:+.3f} "
              f"[{x['dap_ctrl_lo']:+.3f},{x['dap_ctrl_hi']:+.3f}]")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = [('baseline_s0', '(1) Baseline', '#257de0', '-'), ('focal_s0', '(2) + Focal (A)', '#f47230', '-'),
            ('selfattn_s0', '(3) Self-attn, no $L_R$ (B)', '#00b894', '-'), ('focal_selfattn_s0', '(4) A + B', '#f2a600', '-'),
            ('no_rank_s0', 'w/o $L_R$ (control)', '#808080', '--')]
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for r, lab, c, ls in show:
        R, P, Tt = curves[r]
        ax[0].plot(R, P, ls, color=c, lw=1.2, label=lab)
        ax[1].plot(R, Tt, ls, color=c, lw=1.2)
    for x in ax:
        x.axvline(0.8, color='#bbbbbb', lw=0.7, ls=':')
        x.set_xlabel('Recall'); x.set_xlim(0, 1); x.grid(color='#eeeeee', lw=0.5)
    ax[0].set_ylabel('Precision'); ax[0].set_ylim(0.3, 1.0)
    ax[1].set_ylabel('Time to accident (s)'); ax[1].set_ylim(0, 5)
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=5, fontsize=6.5, frameon=False, loc='upper center')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(a.out, 'fig_pr_tta.png'), dpi=300)
    print('wrote', os.path.join(a.out, 'fig_pr_tta.png'))


if __name__ == '__main__':
    main()
