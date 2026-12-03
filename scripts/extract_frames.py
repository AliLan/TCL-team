"""Extract DAD and CCD mp4s into the frame folders RARE's loaders expect.

DAD:  Data/DAD/frames/{training,testing}/{positive,negative}/{id}/000001.jpg ... 000100.jpg
CCD:  Data/CCD/frames/{training,testing}/{positive,negative}/{id}/000001.jpg ... 000050.jpg

CCD split comes from vgg16_features/train.txt and test.txt.
Already-complete video folders are skipped, so the script can be resumed.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

DATA = Path(r"D:\Anticipation\Anticipation\Data")
JPEG_QUALITY = 90
WORKERS = 8


def extract_one(src: str, dst: str, n_frames: int) -> str:
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)

    if sum(1 for p in dst_path.glob("*.jpg")) >= n_frames:
        return "skip"

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return "open_fail"

    written = 0
    index = 0
    try:
        while index < n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            out = dst_path / f"{index:06d}.jpg"
            if not out.exists():
                cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                written += 1
    finally:
        cap.release()

    if index < n_frames:
        return f"short:{index}"
    return "ok" if written else "skip"


def dad_jobs() -> list[tuple[str, str, int]]:
    src_root = DATA / "DAD" / "Dachcam_dataset" / "videos"
    dst_root = DATA / "DAD" / "frames"
    jobs = []
    for split in ("training", "testing"):
        for label in ("positive", "negative"):
            for src in sorted((src_root / split / label).glob("*.mp4")):
                dst = dst_root / split / label / src.stem
                jobs.append((str(src), str(dst), 100))
    return jobs


def ccd_jobs() -> list[tuple[str, str, int]]:
    videos = DATA / "CCD" / "videos"
    dst_root = DATA / "CCD" / "frames"
    split_files = {
        "training": DATA / "CCD" / "vgg16_features" / "train.txt",
        "testing": DATA / "CCD" / "vgg16_features" / "test.txt",
    }
    jobs = []
    for split, list_path in split_files.items():
        for line in list_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rel = line.split()[0].replace("\\", "/")
            label, name = rel.split("/", 1)
            video_id = Path(name).stem
            src_dir = videos / ("Crash-1500" if label == "positive" else "Normal")
            src = src_dir / f"{video_id}.mp4"
            dst = dst_root / split / label / video_id
            jobs.append((str(src), str(dst), 50))
    return jobs


def main() -> None:
    anno = DATA / "CCD" / "Crash-1500.txt"
    src_anno = DATA / "CCD" / "videos" / "Crash-1500.txt"
    if src_anno.exists() and not anno.exists():
        anno.write_bytes(src_anno.read_bytes())

    jobs = dad_jobs() + ccd_jobs()
    print(f"jobs={len(jobs)} workers={WORKERS}", flush=True)

    counts = {"ok": 0, "skip": 0, "open_fail": 0, "short": 0, "missing": 0}
    missing = []
    short = []

    pending = []
    for src, dst, n_frames in jobs:
        if not Path(src).exists():
            counts["missing"] += 1
            missing.append(src)
            continue
        pending.append((src, dst, n_frames))

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(extract_one, src, dst, n): (src, dst, n)
            for src, dst, n in pending
        }
        done = 0
        for fut in as_completed(futures):
            done += 1
            status = fut.result()
            src, dst, _ = futures[fut]
            if status.startswith("short"):
                counts["short"] += 1
                short.append(f"{src} {status}")
            else:
                counts[status] = counts.get(status, 0) + 1
            if done % 50 == 0 or done == len(futures):
                print(f"{done}/{len(futures)} {counts}", flush=True)

    print("DONE", counts, flush=True)
    if missing:
        print("MISSING", *missing[:20], sep="\n", flush=True)
    if short:
        print("SHORT", *short[:20], sep="\n", flush=True)


if __name__ == "__main__":
    main()
