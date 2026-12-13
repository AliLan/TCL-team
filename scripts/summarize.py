"""Collect all finished runs into RESULTS.md / results.csv (run from the repo root, D:\\Anticipation\\rare_colab_patch).

For each run: best validation epoch (from epoch_log.txt), the one-time test result (test_best.json),
test metrics without the 17 dark clips (from test_best.npz), and, if present, speed_*.json.
"""
import csv, json, os, sys
import numpy as np

sys.path.insert(0, os.getcwd())
from eval_ckpt import metrics_from_scores  # noqa: E402

# Folder that holds one sub-folder per run; pass it as the first argument or set RUNS_ROOT.
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('RUNS_ROOT', r'D:\Anticipation\runs_v2')
RUNS = [('baseline_s0', 'RARE baseline (ours)'), ('focal_s0', 'Track A: + focal loss'),
        ('selfattn_s0', 'Track B: learned self-attn, no L_R'), ('focal_selfattn_s0', 'A + B'),
        ('no_rank_s0', 'Table 3 (b) w/o L_R'), ('no_backbone_s0', 'Table 3 (c) w/o F_backbone'),
        ('no_neck_s0', 'Table 3 (d) w/o F_neck'), ('baseline_s1', 'RARE baseline, seed 1')]
PAPER = {'baseline_s0': (62.2, 2.51), 'no_rank_s0': (56.3, 2.53), 'no_backbone_s0': (54.0, 2.58),
         'no_neck_s0': (56.0, 2.52), 'baseline_s1': (62.2, 2.51)}
DARK = set(open(os.path.join('taa', 'data_splits', 'dad_test_dark.txt')).read().split())


def epoch_rows(d):
    p = os.path.join(d, 'epoch_log.txt')
    if not os.path.isfile(p):
        return {}
    lines = open(p).read().split('\n')
    head, rows = lines[0].split(), {}
    for l in lines[1:]:
        if l.strip():
            r = dict(zip(head, l.split()))
            if r.get('val_ap', 'nan') != 'nan':
                rows[int(r['epoch'])] = r
    return rows


out, md = [], []
for run, label in RUNS:
    d = os.path.join(ROOT, run)
    rows = epoch_rows(d)
    row = {'run': run, 'label': label, 'epochs_done': len(rows)}
    if rows:
        be = max(rows, key=lambda e: float(rows[e]['val_ap']))
        row.update(best_epoch=be, val_ap=float(rows[be]['val_ap']), val_mtta=float(rows[be]['val_mtta']),
                   min_per_epoch=round(np.median([float(r['seconds']) for r in rows.values()]) / 60, 1))
    tj = os.path.join(d, 'test_best.json')
    if os.path.isfile(tj):
        t = json.load(open(tj))
        row.update(test_epoch=t['epoch'], test_ap=t['ap'], test_mtta=t['mtta'], test_tta_r80=t.get('tta_r80'))
        sc = np.load(os.path.join(d, 'test_best.npz'))
        keys = np.array([('positive/' if l else 'negative/') + v for v, l in zip(sc['video_ids'], sc['labels'])])
        dark = np.array([k in DARK for k in keys])
        nd = metrics_from_scores(sc['labels'], sc['probs'], keep=~dark)
        row.update(test_ap_no_dark=nd['ap'], test_mtta_no_dark=nd['mtta'], n_dark=int(dark.sum()))
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.startswith('speed_') and f.endswith('.json'):
            s = json.load(open(os.path.join(d, f)))
            row.update(gpu=s['gpu'], fp32_ms=s['fp32']['ms_per_frame'], fp16_ms=s['fp16_autocast']['ms_per_frame'],
                       detector_ms=s['fp32']['detector_ms_per_frame'])
    if run in PAPER:
        row.update(paper_ap=PAPER[run][0], paper_mtta=PAPER[run][1])
    out.append(row)

cols = sorted({k for r in out for k in r}, key=lambda k: list(out[0]).index(k) if k in out[0] else 99)
with open(os.path.join(ROOT, 'results.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(out)


def f(v, p=3):
    return '—' if v is None else (f'{v:.{p}f}' if isinstance(v, float) else str(v))


md.append('# RARE reproduction on DAD — results (local RTX 5070, batch 2, 20 epochs, epoch chosen on validation)\n')
md.append('| Run | Epochs | Best val epoch | Val AP | Val mTTA | **Test AP** | **Test mTTA** | TTA@R80 | Test AP w/o dark | Paper AP / mTTA | min/epoch |')
md.append('|---|---|---|---|---|---|---|---|---|---|---|')
for r in out:
    paper = f"{r['paper_ap']} / {r['paper_mtta']}" if 'paper_ap' in r else '—'
    md.append(f"| {r['label']} | {r['epochs_done']}/20 | {f(r.get('best_epoch'))} | {f(r.get('val_ap'))} | {f(r.get('val_mtta'), 2)} | "
              f"{f(r.get('test_ap'))} | {f(r.get('test_mtta'), 2)} | {f(r.get('test_tta_r80'), 2)} | {f(r.get('test_ap_no_dark'))} | "
              f"{paper} | {f(r.get('min_per_epoch'), 1)} |")
sp = [r for r in out if 'fp32_ms' in r]
if sp:
    md.append('\n## Speed (batch 1, 100-frame clips, after warm-up)\n')
    md.append('| Run | GPU | FP32 ms/frame | FP16 ms/frame | YOLOv10x alone ms/frame | Paper |')
    md.append('|---|---|---|---|---|---|')
    for r in sp:
        md.append(f"| {r['label']} | {r['gpu']} | {r['fp32_ms']} | {r['fp16_ms']} | {r['detector_ms']} | 13.6 ms (RTX 6000 Ada) |")
md.append('\nTest numbers are from one evaluation of the validation-selected checkpoint (466 test clips; 17 dark clips per Phase 3 EDA).')
open(os.path.join(ROOT, 'RESULTS.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md))
