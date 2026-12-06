"""Cut the far eval clip down to the central 1920x1080 window of every second exported frame
("eval_far_roi"): frames and draft boxes, without resizing.

Usage: python labeling/crop_far.py --frames data/frames --draft data/labels_draft
"""
import argparse
import glob
import json
import os
from collections import Counter

import cv2

SRC, DST = "eval_far", "eval_far_roi"
ROI_SIZE = (1920, 1080)
EVERY = 2          # of the exported frames (5 fps) -> 2.5 fps
IGNORE = 3         # class id of "ignore" in the draft files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--draft", default="data/labels_draft")
    args = ap.parse_args()

    sum_path = os.path.join(args.draft, "summary.json")
    summary = json.load(open(sum_path))
    W, H = summary["clips"][SRC]["image_size"]
    rw, rh = ROI_SIZE
    x0, y0 = (W - rw) // 2, (H - rh) // 2

    for d in (os.path.join(args.frames, DST), os.path.join(args.draft, DST)):
        os.makedirs(d, exist_ok=True)
        for old in glob.glob(os.path.join(d, "*")):
            os.remove(old)

    stats = Counter()
    for txt in sorted(glob.glob(os.path.join(args.draft, SRC, "*.txt")))[::EVERY]:
        frame = os.path.basename(txt)[:-4]
        name = frame.replace(SRC, DST)
        img = cv2.imread(os.path.join(args.frames, SRC, frame + ".jpg"))
        assert img is not None and img.shape[:2] == (H, W), frame
        cv2.imwrite(os.path.join(args.frames, DST, name + ".jpg"), img[y0:y0 + rh, x0:x0 + rw],
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        stats["frames"] += 1
        with open(os.path.join(args.draft, DST, name + ".txt"), "w") as fh:
            for line in open(txt):
                c, cx, cy, w, h, score = line.split()
                c, cx, cy, w, h = int(c), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                x1, y1, x2, y2 = cx - w / 2 - x0, cy - h / 2 - y0, cx + w / 2 - x0, cy + h / 2 - y0
                a1, b1, a2, b2 = max(0.0, x1), max(0.0, y1), min(float(rw), x2), min(float(rh), y2)
                seen = max(0.0, a2 - a1) * max(0.0, b2 - b1) / (w * h)
                if seen < 0.15:
                    continue
                if seen < 0.5:
                    c = IGNORE
                stats[["vehicle", "check_owl", "check_dino", "ignore"][c]] += 1
                fh.write(f"{c} {(a1 + a2) / 2 / rw:.6f} {(b1 + b2) / 2 / rh:.6f} "
                         f"{(a2 - a1) / rw:.6f} {(b2 - b1) / rh:.6f} {score}\n")

    summary["clips"][DST] = {"image_size": [rw, rh], "full_size": [W, H], "roi_xywh": [x0, y0, rw, rh],
                             "source": SRC, **dict(stats)}
    with open(sum_path, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(DST, dict(stats), "| window x0,y0 =", (x0, y0))


if __name__ == "__main__":
    main()
