# Reproducing and Extending RARE for Real-Time Traffic Accident Anticipation

**CECS 551 Advanced Artificial Intelligence, Fall 2026, CSULB · Team TCL**
Lihua Lan, Christopher Escobar, Khanh Thuan Nguyen

This repository reproduces **RARE** (Real-time Accident anticipation with Reused Embeddings),
from *Real-time Traffic Accident Anticipation with Feature Reuse* (Song & Lee, ICIP 2025,
[arXiv:2505.17449](https://arxiv.org/abs/2505.17449)), on the
Dashcam Accident Dataset (DAD), fixes issues we found in the official code, and tests two
extensions:

- **Track A:** focal loss on top of the AdaLEA anticipation loss
- **Track B:** a learned, per-clip object self-attention layer in place of the attention ranking loss

We also rerun the paper's Table 3 ablations (without the ranking loss L_R, without backbone
features, without neck features).

The model code builds on the authors' implementation,
[Songinpyo/RARE-ICIP2025](https://github.com/Songinpyo/RARE-ICIP2025) at commit `179e3b4`.
The first commit of this repository is an unmodified copy of that code, so `git diff 93cac8e`
shows exactly what we changed. The original README is kept in
[`docs/RARE_upstream_README.md`](docs/RARE_upstream_README.md).

## Main results (DAD test set, 466 clips)

20 epochs per run on one NVIDIA RTX 5070, batch size 2. The epoch is chosen on our validation
split and the test set is scored once.

| Run | Test AP | Test mTTA (s) | Paper AP / mTTA |
|---|---|---|---|
| RARE baseline (seed 0) | **0.622** | 2.34 | 62.2 / 2.51 |
| RARE baseline (seed 1) | 0.555 | 3.12 | 62.2 / 2.51 |
| Track A: + focal loss | 0.607 | 2.33 | — |
| Track B: learned self-attention, no L_R | 0.424 | 3.58 | — |
| Track A + B | 0.464 | 3.54 | — |
| Table 3 (b): w/o L_R | 0.471 | 3.32 | 56.3 / 2.53 |
| Table 3 (c): w/o F_backbone | 0.585 | 2.58 | 54.0 / 2.58 |
| Table 3 (d): w/o F_neck | 0.586 | 2.58 | 56.0 / 2.52 |

Speed at batch size 1: 20.7 ms/frame for the full model (FP32), of which 15.6 ms is the
YOLOv10x detector, on an RTX 5070. The paper reports 13.6 ms/frame on an RTX 6000 Ada.

The full tables, including validation scores, TTA at 80% recall and results without the 17 dark
test clips, are in [`results/RESULTS.md`](results/RESULTS.md).

## What we changed in the official code

| # | Official code | This repository | File |
|---|---|---|---|
| 1 | Ground-truth boxes stay at the original video resolution and are compared with 640×640 detections, so only 0.2% of accident-related boxes match a detection (1 of 628, IoU > 0.5) and L_R has almost no effect | Boxes are scaled to 640×640 per clip and flipped together with the image (66.6% match, 418 of 628; measured on 20 positive test clips) | `taa/dataset/DAD.py` |
| 2 | Best epoch is picked on the test set | 193-clip validation split carved from the training set; epoch picked on validation, test scored once; LR scheduler uses validation loss | `taa/_taa_tools/make_dad_split.py`, `taa/data_splits/`, `main_taa.py` |
| 3 | AdaLEA's Φ(e−1) is always 0 | Uses the previous epoch's validation mTTA, as the paper describes | `taa/model/taa_yolov10.py` |
| 4 | — | Option for focal loss (Track A): `loss.focal_gamma` | `taa/model/taa_yolov10.py` |
| 5 | — | Option for masked per-clip object self-attention (Track B): `model.obj_self_attn` | `taa/model/taa_yolov10.py` |
| 6 | — | Table 3 ablations through `model.obj_feats_mode` and `loss.lambda_attn` | `taa/model/taa_yolov10.py` |
| 7 | — | Resumable training (`latest.pth`, `best_model.pth`), gradient checkpointing, per-epoch logs | `main_taa.py`, `taa/util/logger.py` |
| 8 | — | Batch-1 evaluation that saves per-clip scores; speed benchmark | `eval_ckpt.py`, `taa/_taa_tools/bench_speed.py` |

Other differences from the paper: batch size 2 on one GPU (the paper uses 4), a fixed 20-epoch
schedule, and a newer PyTorch version than the one pinned in `requirements.txt`.

## Repository layout

```
.
├── main_taa.py                  # training (single GPU); takes a YAML config
├── eval_ckpt.py                 # evaluate one checkpoint: AP, mTTA, TTA@R80, per-clip scores
├── taa/
│   ├── configs/taa_DAD_colab.yaml   # config used for all our runs
│   ├── data_splits/             # our train / val lists and the 17 dark test clips
│   ├── dataset/                 # DAD and CCD loaders
│   ├── model/taa_yolov10.py     # RARE model, losses, Track A and Track B
│   ├── util/                    # metrics and logging
│   └── _taa_tools/              # split, speed benchmark, dataset helpers
├── ultralytics/                 # modified YOLOv10 used as the detector (from the official repo)
├── tests/test_colab_changes.py  # unit checks for our changes
├── notebooks/RARE_Colab_Reproduction_v2.ipynb   # end-to-end Colab pipeline
├── scripts/
│   ├── extract_frames.py        # DAD/CCD videos → frame folders
│   ├── run_queue.ps1            # runs all 8 experiments in sequence on a local Windows GPU
│   ├── summarize.py             # builds RESULTS.md and results.csv from the run folders
│   ├── plot_val_curves.py       # validation AP / mTTA per epoch (report Fig. 5)
│   ├── analyze_test_scores.py   # official metric in NumPy, paired bootstrap CIs, PR / TTA curves (Table IV, Fig. 4)
│   ├── plot_risk_analysis.py    # per-frame risk curves and attention entropy (Figs. 6, 7)
│   └── plot_architecture.py     # model diagram with Track A / B and our fixes (Fig. 2)
├── results/
│   ├── RESULTS.md, results.csv  # summary tables
│   ├── experiments/<run>/       # config, per-epoch metrics, test result, per-clip test scores, speed
│   ├── bootstrap_ci.json        # 95% bootstrap intervals for every run and difference
│   ├── fig*.png                 # figures of the report
│   └── phase3_eda/              # dataset analysis figures and statistics
└── docs/                        # architecture figure and the original README
```

## Reproducing the results

### 1. Prerequisites

- Python 3.10 or newer, an NVIDIA GPU with at least 16 GB of memory (we used an RTX 5070 locally
  and an L4 on Colab; a T4 is too slow, about 7 hours per epoch)
- About 25 GB of disk space for the extracted DAD frames
- `ffmpeg` (Colab has it), or OpenCV for `scripts/extract_frames.py`

### 2. Install

```bash
git clone https://github.com/AliLan/TCL-team.git
cd TCL-team
pip install torch torchvision            # a CUDA build that matches your GPU
pip install -e . --no-deps               # installs the bundled ultralytics (YOLOv10)
pip install "huggingface-hub==0.23.2" safetensors h5py py-cpuinfo thop pyyaml scipy scikit-learn opencv-python tqdm
python tests/test_colab_changes.py       # should print several "ok test_..." lines
```

`requirements.txt` is the official file (it pins PyTorch 2.0.1). We used newer PyTorch builds,
which recent GPUs need: all results in `results/` come from PyTorch 2.7.0 with CUDA 12.8 on one
NVIDIA GeForce RTX 5070 (Windows). `huggingface-hub` must stay at 0.23.2 so that
`YOLOv10.from_pretrained('jameslahm/yolov10x')` can download the detector weights.

### 3. Get the dataset

The dataset is not in this repository.

1. Download the DAD videos from the dataset authors:
   [smallcorgi/Anticipating-Accidents](https://github.com/smallcorgi/Anticipating-Accidents).
2. Download the object annotations from the link in the same README.
3. Extract frames with `scripts/extract_frames.py` (set `DATA` at the top of the file), or let
   the Colab notebook do it. The loader expects:

```
DAD/
├── frames/{training,testing}/{positive,negative}/<video_id>/000001.jpg … 000100.jpg
└── annotation/<video_id>.txt      # frame track_id class x1 y1 x2 y2 is_related
```

Expected counts: 455 positive and 829 negative training clips, 165 positive and 301 negative
test clips. Our train/validation lists are already in `taa/data_splits/`. To regenerate them:

```bash
python taa/_taa_tools/make_dad_split.py --root /path/to/DAD --out taa/data_splits
```

### 4. Train

Set `dataset.root_path` and `logging.output_dir` in `taa/configs/taa_DAD_colab.yaml`, then:

```bash
python main_taa.py taa/configs/taa_DAD_colab.yaml
```

To run the other experiments, change these fields (the exact config of every run is in
`results/experiments/<run>/config.yaml`):

| Run | Change |
|---|---|
| Track A | `loss.focal_gamma: 2.0` |
| Track B | `loss.lambda_attn: 0`, `model.obj_self_attn: true` |
| A + B | all three of the above |
| w/o L_R | `loss.lambda_attn: 0` |
| w/o F_backbone | `model.obj_feats_mode: 'p3p4p5'` |
| w/o F_neck | `model.obj_feats_mode: 'backbone'` |

One run takes about 19 hours on an RTX 5070 (57 min/epoch) or about 10 hours on a Colab L4.
Training resumes from `latest.pth` if it is interrupted.

### 5. Evaluate and measure speed

```bash
python eval_ckpt.py --config CFG.yaml --ckpt OUT_DIR/checkpoints/best_model.pth \
    --split testing --out results/my_run_test
python taa/_taa_tools/bench_speed.py --config CFG.yaml \
    --ckpt OUT_DIR/checkpoints/best_model.pth --clips 2 --out speed.json
```

`eval_ckpt.py` writes `my_run_test.json` (AP, mTTA, TTA@R80) and `my_run_test.npz`
(per-clip scores, used to compute results without the dark clips). Expected output for the
baseline: AP ≈ 0.62, mTTA ≈ 2.3 s.

### 6. Rebuild the result tables and figure from the saved runs

Every run folder under `results/experiments/` keeps the files needed to recompute the tables
without the dataset or checkpoints: `epoch_log.txt` and `eval_log.csv` (validation metrics per
epoch), `test_best.json` (the one-time test result) and `test_best.npz` (per-clip test scores).

```bash
python scripts/summarize.py results/experiments   # writes RESULTS.md and results.csv into that folder
python scripts/plot_val_curves.py                  # writes results/fig3_val_curves.png
python scripts/analyze_test_scores.py              # bootstrap_ci.json and fig_pr_tta.png (no torch needed)
python scripts/plot_risk_analysis.py               # fig_risk_curves.png and fig_attn_entropy.png
python scripts/plot_architecture.py                # docs/fig_architecture_tracks.png
```

`analyze_test_scores.py` re-implements the official metric (`taa/util/metrics.py`) in NumPy and
prints it next to `test_best.json` for every run, so you can check that it matches before
reading the bootstrap intervals (2,000 stratified, paired resamples of the 466 test clips).
`attn_entropy.csv` (Track B runs) was copied from the training logs.

`summarize.py` uses `test_best.npz` and `taa/data_splits/dad_test_dark.txt` to compute the
results without the 17 dark test clips. `scripts/run_queue.ps1` has the Windows paths we used
(`D:\Anticipation\...`) at the top; change `$root`, `$repo` and `$py` before running it.

### Running on Google Colab

[`notebooks/RARE_Colab_Reproduction_v2.ipynb`](notebooks/RARE_Colab_Reproduction_v2.ipynb)
runs the whole pipeline: it clones the official code at `179e3b4`, applies our changes as a
patch, extracts frames, runs a 5-minute smoke test, trains, evaluates and benchmarks. Set `RUN`
and `SEED` in §1 and run the sections in order. The notebook's comments are in Chinese.

## Upstream files not used in this project

These files come from the official RARE repository and are kept unchanged so that
`git diff 93cac8e` stays clean. None of our results depend on them.

| File or folder | What it is |
|---|---|
| `main_taa_ddp.py`, `evaluate_taa_ddp.py` | multi-GPU (DDP) training and evaluation of the official code |
| `evaluate_taa.py` | official evaluation script (we use `eval_ckpt.py`) |
| `main_simplebaseline_ddp.py`, `taa/model/simple_baseline.py`, `taa/configs/taa_DAD_simplebaseline.yaml` | the paper's simple baseline model |
| `taa/model/taa_yolov10_neuflow.py`, `taa/model/NeuFlow/` | variant with NeuFlow optical flow |
| `taa/model/taa_yolov10_track.py` | variant with object tracking |
| `taa/configs/taa_CCD_yolov10.yaml`, `taa/configs/taa_ROL_yolov10.yaml`, `taa/dataset/CCD.py`, `ccd_check.py` | configs and loaders for the CCD and ROL datasets |
| `taa/configs/taa_DAD_yolov10.yaml` | official DAD config (4 GPUs); our runs use `taa_DAD_colab.yaml` |
| `taa/dataset/DAD_hdf5.py`, `taa/_taa_tools/*hdf5*.py`, `*_visualize_gt.py`, `CCD_split.py`, `DAD_frame_check.py` | HDF5 conversion and visualization helpers |
| `taa/paper/`, `flops.py` | scripts for the paper's feature analysis, timing and FLOPs |
| `app.py`, `taa/demo_visualization.py`, `taa/model/infer.py` | demo and inference helpers |
| `ultralytics/`, `z_Yolov10_README.md` | YOLOv10 code (AGPL-3.0) and its README, used as the detector |

## Model checkpoints

Checkpoints are about 190 MB each and are not stored in git.
<!-- TODO: add a Google Drive or Hugging Face link to best_model.pth for each run -->

## Citation

```bibtex
@inproceedings{song2025rare,
  title     = {Real-time Traffic Accident Anticipation with Feature Reuse},
  author    = {Song, Inpyo and Lee, Jangwon},
  booktitle = {IEEE International Conference on Image Processing (ICIP)},
  year      = {2025}
}
```

DAD: F.-H. Chan, Y.-T. Chen, Y. Xiang, M. Sun, "Anticipating accidents in dashcam videos,"
ACCV 2016.
