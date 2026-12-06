"""Cut the checked training frames into 640x640 tiles at several scales.
The last 20 % of each clip's frames (one block in time) is validation.

Usage: python detector/make_dataset.py --frames data/frames --labels data/labels_final --out data/dataset
"""
import argparse
import glob
import os
import random
import shutil
from collections import Counter

import cv2
import numpy as np

CLIPS = ["train_A", "train_B", "train_C", "train_D"]
TILE, STRIDE = 640, 480
VAL_SHARE = 0.2
MAX_UP, MAX_CAR, MIN_CAR = 1.5, 150.0, 9.0   # largest enlargement; car length range in tile px
KEEP_VISIBLE, MIN_BOX, KEEP_EMPTY = 0.6, 6.0, 0.2
GREY = (114, 114, 114)


def read_labels(path, w, h):
    out = []
    for line in open(path):
        c, cx, cy, bw, bh = line.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append((int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


def origins(size):
    if size <= TILE:
        return [0]
    return sorted(set(list(range(0, size - TILE, STRIDE)) + [size - TILE]))


def scales_for(median_car):
    s = min(MAX_UP, MAX_CAR / median_car)
    out = []
    while s * median_car >= MIN_CAR and s >= 0.1:
        out.append(round(s, 3))
        s /= 2
    return out


def split(names):
    """Sorted frame names of one clip -> (training frames, validation frames)."""
    n_val = max(1, round(len(names) * VAL_SHARE))
    return names[:len(names) - n_val], names[len(names) - n_val:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--labels", default="data/labels_final")
    ap.add_argument("--out", default="data/dataset")
    args = ap.parse_args()
    rng = random.Random(0)

    shutil.rmtree(args.out, ignore_errors=True)
    for part in ("train", "val"):
        os.makedirs(os.path.join(args.out, "images", part))
        os.makedirs(os.path.join(args.out, "labels", part))

    stats = Counter()
    val_frames = []
    for clip in CLIPS:
        names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.labels, clip, "*.txt")))
        if not names:
            print(clip, "no checked frames, skipped")
            continue
        train_names, val_names = split(names)
        n_val = len(val_names)
        part_of = {**{n: "train" for n in train_names}, **{n: "val" for n in val_names}}
        val_frames += val_names

        first = cv2.imread(os.path.join(args.frames, clip, names[0] + ".jpg"))
        H, W = first.shape[:2]
        lengths = [max(b[3] - b[1], b[4] - b[2]) for n in names
                   for b in read_labels(os.path.join(args.labels, clip, n + ".txt"), W, H) if b[0] == 0]
        scales = scales_for(float(np.median(lengths)))
        print(f"{clip}: {len(names)} frames ({n_val} val), median vehicle {np.median(lengths):.0f} px, scales {scales}")

        for n in names:
            img0 = cv2.imread(os.path.join(args.frames, clip, n + ".jpg"))
            boxes0 = read_labels(os.path.join(args.labels, clip, n + ".txt"), W, H)
            for s in scales:
                img = img0 if s == 1 else cv2.resize(img0, None, fx=s, fy=s,
                                                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
                h, w = img.shape[:2]
                boxes = [(c, x1 * s, y1 * s, x2 * s, y2 * s) for c, x1, y1, x2, y2 in boxes0]
                for y0 in origins(h):
                    for x0 in origins(w):
                        tile = img[y0:y0 + TILE, x0:x0 + TILE].copy()
                        th, tw = tile.shape[:2]
                        keep, drop = [], []
                        for c, x1, y1, x2, y2 in boxes:
                            a1, b1, a2, b2 = max(x1 - x0, 0.0), max(y1 - y0, 0.0), min(x2 - x0, tw), min(y2 - y0, th)
                            if a2 <= a1 or b2 <= b1:
                                continue
                            seen = (a2 - a1) * (b2 - b1) / ((x2 - x1) * (y2 - y1))
                            ok = c == 0 and seen >= KEEP_VISIBLE and max(a2 - a1, b2 - b1) >= MIN_BOX
                            (keep if ok else drop).append((a1, b1, a2, b2))
                        for a1, b1, a2, b2 in drop:
                            hidden = max((max(0.0, min(a2, k[2]) - max(a1, k[0])) * max(0.0, min(b2, k[3]) - max(b1, k[1]))
                                          for k in keep), default=0.0) / ((a2 - a1) * (b2 - b1))
                            if hidden > 0.3:
                                continue  # lies on a kept vehicle: painting would erase that vehicle
                            cv2.rectangle(tile, (int(a1), int(b1)), (int(np.ceil(a2)), int(np.ceil(b2))), GREY, -1)
                            stats["painted"] += 1
                        if not keep and rng.random() > KEEP_EMPTY:
                            continue
                        part = part_of[n]
                        name = f"{n}_s{int(s * 1000):04d}_{x0}_{y0}"
                        cv2.imwrite(os.path.join(args.out, "images", part, name + ".jpg"), tile,
                                    [cv2.IMWRITE_JPEG_QUALITY, 92])
                        with open(os.path.join(args.out, "labels", part, name + ".txt"), "w") as fh:
                            for a1, b1, a2, b2 in keep:
                                fh.write(f"0 {(a1 + a2) / 2 / tw:.6f} {(b1 + b2) / 2 / th:.6f} "
                                         f"{(a2 - a1) / tw:.6f} {(b2 - b1) / th:.6f}\n")
                        stats[f"{part}_tiles"] += 1
                        stats[f"{part}_boxes"] += len(keep)
                        stats[f"{part}_empty_tiles"] += not keep

    with open(os.path.join(args.out, "dataset.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
    with open(os.path.join(args.out, "val_frames.txt"), "w") as fh:
        fh.write("\n".join(val_frames) + "\n")
    print(dict(stats))


if __name__ == "__main__":
    main()
