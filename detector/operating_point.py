"""Choose the frame size and the score threshold of the detector on training clips only,
before it is run on the eval clips. The rule is given in docs/experiments.md, sections 6 and 9.

Usage: python detector/operating_point.py --weights weights/yolo11-p34.pt --out results/operating_point.json
"""
import argparse
import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_dataset import CLIPS, split
from metrics import average_precision, best_f1, read_labels, score_clip
from predict import load, predict_frame

CANDIDATES = [[1280], [1920], [2560], [1280, 2560]]
CLOSE_CLIP, CLOSE_SIZE = "train_D", (1280, 720)
TIE = 0.01


def crop_labels(boxes, x0, y0, w, h):
    """Labels of a window of the frame: a box at least half inside stays, the rest becomes ignore."""
    out = []
    for c, x1, y1, x2, y2 in boxes:
        a1, b1, a2, b2 = max(x1 - x0, 0.0), max(y1 - y0, 0.0), min(x2 - x0, w), min(y2 - y0, h)
        if a2 <= a1 or b2 <= b1:
            continue
        seen = (a2 - a1) * (b2 - b1) / ((x2 - x1) * (y2 - y1))
        out.append((c if seen >= 0.5 else 1, a1, b1, a2, b2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolo11-p34.pt")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--labels", default="data/labels_final")
    ap.add_argument("--out", default="results/operating_point.json")
    args = ap.parse_args()
    model = load(args.weights)

    # (image, labels, long side of the full frame) for both sets
    far, close = [], []
    for clip in CLIPS:
        names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.labels, clip, "*.txt")))
        for n in split(names)[1]:
            img = cv2.imread(os.path.join(args.frames, clip, n + ".jpg"))
            h, w = img.shape[:2]
            boxes = read_labels(os.path.join(args.labels, clip, n + ".txt"), w, h)
            far.append((n, img, boxes, max(h, w)))
            if clip == CLOSE_CLIP:
                cw, ch = CLOSE_SIZE
                x0, y0 = (w - cw) // 2, (h - ch) // 2
                close.append((n, img[y0:y0 + ch, x0:x0 + cw], crop_labels(boxes, x0, y0, cw, ch), cw))

    def run(items, sizes):
        dets, n_gt = [], 0
        for n, img, boxes, long_side in items:
            d, g = score_clip({n: boxes}, {n: predict_frame(model, img, sizes, long_side).tolist()}, long_side)
            dets += d
            n_gt += len(g)
        return dets, n_gt

    table = []
    for sizes in CANDIDATES:
        (fd, fn), (cd, cn) = run(far, sizes), run(close, sizes)
        row = {"sizes": sizes, "ap_val_frames": average_precision(fd, fn), "ap_close_crops": average_precision(cd, cn)}
        row["mean_ap"] = (row["ap_val_frames"] + row["ap_close_crops"]) / 2
        row["conf"], row["f1"] = best_f1(fd + cd, fn + cn)
        table.append(row)
        print(f"sizes {str(sizes):13s} AP val frames {row['ap_val_frames']:.3f} | AP close crops {row['ap_close_crops']:.3f} | "
              f"mean {row['mean_ap']:.3f} | best F1 {row['f1']:.3f} at score {row['conf']:.2f}")
    top = max(r["mean_ap"] for r in table)
    best = min((r for r in table if r["mean_ap"] >= top - TIE), key=lambda r: sum(v * v for v in r["sizes"]))
    print(f"chosen: sizes {best['sizes']}, score threshold {best['conf']:.2f} "
          f"({len(far)} validation frames, {len(close)} close-range crops)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"sizes": best["sizes"], "conf": round(best["conf"], 3), "weights": args.weights,
                   "validation_frames": len(far), "close_range_crops": len(close), "candidates": table}, fh, indent=1)


if __name__ == "__main__":
    main()
