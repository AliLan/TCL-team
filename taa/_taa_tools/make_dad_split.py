"""Carve a validation split out of the official DAD training folder (CECS 551 Phase 3, Sec. 5.2).

Clips that share a numeric id (positive/000123 and negative/000123) are one group and always
land on the same side. Each group holds at most one positive, so drawing groups gives an exact
positive count: N_VAL_POS paired groups, then single negatives until the validation set has
N_VAL clips. Default 1,091 train (387 pos) / 193 val (68 pos).

python taa/_taa_tools/make_dad_split.py --root /content/data/DAD --out taa/data_splits
"""
import argparse
import os
import random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='DAD root that holds frames/training/{positive,negative}')
    ap.add_argument('--out', default='taa/data_splits')
    ap.add_argument('--n_val', type=int, default=193)
    ap.add_argument('--n_val_pos', type=int, default=68)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    groups = defaultdict(list)  # id -> ['positive/000123', 'negative/000123']
    for cat in ('positive', 'negative'):
        d = os.path.join(a.root, 'frames', 'training', cat)
        for vid in sorted(os.listdir(d)):
            groups[vid].append(f'{cat}/{vid}')
    with_pos = sorted(g for g, m in groups.items() if any(x.startswith('positive/') for x in m))
    neg_only = sorted(g for g, m in groups.items() if g not in set(with_pos))
    assert all(sum(x.startswith('positive/') for x in groups[g]) == 1 for g in with_pos)

    rng = random.Random(a.seed)
    val_groups = rng.sample(with_pos, a.n_val_pos)
    n_val = sum(len(groups[g]) for g in val_groups)
    rng.shuffle(neg_only)
    for g in neg_only:
        if n_val >= a.n_val:
            break
        val_groups.append(g)
        n_val += len(groups[g])
    assert n_val == a.n_val, f'could not reach exactly {a.n_val} val clips ({n_val})'

    val = sorted(x for g in val_groups for x in groups[g])
    val_set = set(val)
    train = sorted(x for m in groups.values() for x in m if x not in val_set)
    os.makedirs(a.out, exist_ok=True)
    for name, clips in (('dad_train.txt', train), ('dad_val.txt', val)):
        with open(os.path.join(a.out, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write('\n'.join(clips) + '\n')
        pos = sum(c.startswith('positive/') for c in clips)
        print(f'{name}: {len(clips)} clips, {pos} positive, {len(clips) - pos} negative')
    ids_train = {c.split('/')[1] for c in train}
    ids_val = {c.split('/')[1] for c in val}
    print('shared ids between train and val:', len(ids_train & ids_val))


if __name__ == '__main__':
    main()
