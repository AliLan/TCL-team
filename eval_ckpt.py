"""Evaluate one RARE checkpoint on a DAD split and save metrics plus per-clip scores.

python eval_ckpt.py --config CFG.yaml --ckpt best_model.pth --split testing --out results/x_test
    -> x_test.json  (AP, mTTA, TTA@R80, P@R80, epoch, ...)
    -> x_test.npz   (video_ids, labels, probs (N, 100)) for subset analysis later

Batch size is 1: the official object TransformerLayer mixes the objects of all clips
in a batch, so a batch of 1 keeps every clip's score independent of its neighbours.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taa.configs.config import Config  # noqa: E402
from taa.dataset.DAD import create_dad_loader  # noqa: E402
from taa.util.metrics import TAAMetrics  # noqa: E402
from main_taa import build_model, _load_model_state_tolerant  # noqa: E402


def score_clips(model, loader, device):
    ids, labels, probs = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc='Eval', mininterval=30):
            out = model(batch['frames'].to(device))
            p = torch.softmax(torch.stack(out['risk_score'], dim=1), dim=2)[:, :, 1]  # (B, T)
            probs.append(p.float().cpu().numpy())
            labels.extend(int(x) for x in batch['is_positive'])
            ids.extend(batch['video_ids'])
    return ids, np.array(labels), np.concatenate(probs, axis=0)


def metrics_from_scores(labels, probs, dataset='DAD', keep=None):
    """AP / mTTA with the official TAAMetrics, optionally on a subset (bool mask)."""
    if keep is not None:
        labels, probs = labels[keep], probs[keep]
    T = probs.shape[1]
    preds = torch.from_numpy(probs.reshape(-1))
    targets = torch.from_numpy(np.repeat(labels, T))
    m = TAAMetrics(dataset=dataset).calculate_metrics(predictions=preds, targets=targets)
    return {k: float(v) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='testing', help="frames folder: 'testing' or 'training'")
    ap.add_argument('--list', default=None, help='optional clip list, e.g. taa/data_splits/dad_val.txt')
    ap.add_argument('--out', required=True, help='output path without extension')
    ap.add_argument('--num_workers', type=int, default=None)
    a = ap.parse_args()

    cfg = Config.load_config(a.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(cfg, device)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    _load_model_state_tolerant(model, ck['model_state_dict'])

    nw = cfg['train']['num_workers'] if a.num_workers is None else a.num_workers
    loader = create_dad_loader(root_path=cfg['dataset']['root_path'], split=a.split, list_file=a.list,
                               augment=False, batch_size=1, num_workers=nw,
                               img_size=cfg['dataset']['img_size'], drop_last=False)
    ids, labels, probs = score_clips(model, loader, device)
    res = metrics_from_scores(labels, probs, cfg['dataset']['name'])
    res.update(ckpt=a.ckpt, epoch=ck.get('epoch'), split=a.split, list=a.list,
               n_clips=len(ids), n_pos=int(labels.sum()),
               gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out + '.npz', video_ids=np.array(ids), labels=labels, probs=probs)
    with open(a.out + '.json', 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
