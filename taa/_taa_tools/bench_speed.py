"""Inference speed of RARE at batch size 1 (CECS 551 Phase 3, Sec. 5.1 'Speed').

Runs whole 100-frame test clips (the model is recurrent, so it is timed the way it runs online),
after a warm-up clip, with torch.cuda.synchronize() around each clip, and reports ms per frame.
Also times the YOLOv10x detector alone, so the RARE head's share is visible.

python taa/_taa_tools/bench_speed.py --config CFG.yaml --ckpt best_model.pth --clips 2 --out speed.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from taa.configs.config import Config  # noqa: E402
from taa.dataset.DAD import DADDataset  # noqa: E402
from main_taa import build_model, _load_model_state_tolerant  # noqa: E402


def time_clip(fn, x):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / x.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--clips', type=int, default=2, help='timed clips per setting (100 frames each)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cfg = Config.load_config(a.config)
    dev = torch.device('cuda')
    model = build_model(cfg, dev)
    if a.ckpt:
        _load_model_state_tolerant(model, torch.load(a.ckpt, map_location='cpu', weights_only=False)['model_state_dict'])
    model.eval()
    ds = DADDataset(cfg['dataset']['root_path'], 'testing', img_size=cfg['dataset']['img_size'], augment=False)
    clips = [ds[i]['frames'].unsqueeze(0).to(dev) for i in range(a.clips + 1)]  # first one is warm-up

    def detector_only(x):
        for t in range(x.shape[1]):
            model.detector.predict(source=x[:, t], imgsz=640, conf=model.conf_thresh, verbose=False)

    res = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'batch_size': 1,
           'frames_per_clip': int(clips[0].shape[1]), 'timed_clips': a.clips}
    with torch.no_grad():
        for tag, ctx in (('fp32', torch.autocast('cuda', enabled=False)),
                         ('fp16_autocast', torch.autocast('cuda', dtype=torch.float16))):
            with ctx:
                time_clip(model, clips[0])
                full = [time_clip(model, c) for c in clips[1:]]
                time_clip(detector_only, clips[0])
                det = [time_clip(detector_only, c) for c in clips[1:]]
            ms, dms = sum(full) / len(full), sum(det) / len(det)
            res[tag] = {'ms_per_frame': round(ms, 2), 'fps': round(1000 / ms, 1),
                        'detector_ms_per_frame': round(dms, 2), 'head_ms_per_frame': round(ms - dms, 2)}
    res['paper'] = {'ms_per_frame': 13.6, 'fps': 73.3, 'gpu': 'RTX 6000 Ada'}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
