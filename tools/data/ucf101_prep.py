"""Decode UCF101 into 64 x 64 RGB frames for next-input prediction (one uint8 array per split).

    python tools/data/ucf101_prep.py --root ~/datasets/ucf101 [--fps 10] [--size 64] [--split 1] [--workers 8]

Each clip: ffmpeg, `fps` frames a second, centre-cropped to a square, area-resized to size x size. Writes
<root>/prep_<size>_<fps>fps/{train,test}{split}.u8 (all frames, (frames, size, size, 3), concatenated) and
.json (per clip: file, class index, first frame, frame count). Official split lists
(ucfTrainTestlist/trainlist0N.txt, testlist0N.txt).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def decode(args: tuple[str, int, int]) -> np.ndarray | None:
    path, fps, size = args
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf",
           f"fps={fps},crop='min(iw,ih)':'min(iw,ih)',scale={size}:{size}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True, timeout=120).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    n = len(raw) // (size * size * 3)
    return np.frombuffer(raw[: n * size * size * 3], np.uint8).reshape(n, size, size, 3) if n else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    lists = a.root / "ucfTrainTestlist"
    classes = {}
    for line in (lists / "classInd.txt").read_text().split("\n"):
        if line.strip():
            i, name = line.split()
            classes[name] = int(i) - 1
    out = a.root / f"prep_{a.size}_{a.fps}fps"
    out.mkdir(exist_ok=True)
    for part in ("train", "test"):
        names = [ln.split()[0] for ln in (lists / f"{part}list0{a.split}.txt").read_text().split("\n") if ln.strip()]
        jobs = [(str(a.root / "UCF-101" / n), a.fps, a.size) for n in names]
        index, first = [], 0
        with open(out / f"{part}{a.split}.u8", "wb") as f, Pool(a.workers) as pool:
            for name, arr in zip(names, pool.imap(decode, jobs, chunksize=4)):
                if arr is None or len(arr) < 8:
                    continue
                f.write(arr.tobytes())
                index.append({"file": name, "cls": classes[name.split("/")[0]], "start": first, "n": len(arr)})
                first += len(arr)
        (out / f"{part}{a.split}.json").write_text(json.dumps({"size": a.size, "fps": a.fps, "frames": first,
                                                                "clips": index}))
        print(json.dumps({"part": part, "clips": len(index), "of": len(names), "frames": first}), flush=True)


if __name__ == "__main__":
    main()
