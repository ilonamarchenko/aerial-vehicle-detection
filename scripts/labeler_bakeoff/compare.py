"""Compare the three labelling candidates on the comparison frames: agreement counts and overlay images.

Usage: python scripts/labeler_bakeoff/compare.py data/bakeoff/frames data/bakeoff/preds data/bakeoff/viz
"""
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

ALL_MODELS = {"yolo11x": "Y", "gdino_tiny": "G", "owlv2_base": "O"}
MODELS = dict(ALL_MODELS)  # narrowed in main() to the models that have predictions
THRESH = {"yolo11x": 0.25, "gdino_tiny": 0.30, "owlv2_base": 0.20}
COLORS = {3: (60, 220, 60), 2: (0, 220, 255), 1: (40, 40, 255)}  # BGR


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def cluster(per_model):
    """Greedy: each box joins the first cluster it overlaps (one box per model per cluster)."""
    clusters = []
    for m, boxes in per_model.items():
        for b in boxes:
            best, best_iou = None, 0.5
            for c in clusters:
                if m in c["members"]:
                    continue
                v = iou(b[:4], c["box"])
                if v >= best_iou:
                    best, best_iou = c, v
            if best is None:
                clusters.append({"box": list(b[:4]), "members": {m: b}})
            else:
                best["members"][m] = b
    return clusters


def draw(img, clusters, scale=1.0, offset=(0, 0)):
    out = img.copy()
    for c in clusters:
        x1, y1, x2, y2 = [int(round((v - o) * scale)) for v, o in zip(c["box"], offset * 2)]
        n = len(c["members"])
        n = 3 if n == len(MODELS) else (1 if n == 1 else 2)
        tag = "".join(MODELS[m] for m in MODELS if m in c["members"])
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[n], 2)
        cv2.putText(out, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[n], 1)
    return out


def main():
    frames_dir, preds_dir, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    for m in list(MODELS):
        if not os.path.exists(os.path.join(preds_dir, f"{m}.json")):
            del MODELS[m]
    preds = {m: json.load(open(os.path.join(preds_dir, f"{m}.json"))) for m in MODELS}
    frames = sorted(preds["yolo11x"]["frames"])
    stats = defaultdict(lambda: defaultdict(int))
    sizes = defaultdict(list)

    for f in frames:
        clip = "_".join(f.split("_")[:2])
        per_model = {m: [b for b in preds[m]["frames"][f] if b[4] >= THRESH[m]] for m in MODELS}
        cl = cluster(per_model)
        for m in MODELS:
            stats[clip][f"n_{m}"] += len(per_model[m])
        for c in cl:
            tag = "".join(MODELS[m] for m in MODELS if m in c["members"])
            stats[clip][tag] += 1
            sizes[clip].append(max(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]))

        img = cv2.imread(os.path.join(frames_dir, f))
        H, W = img.shape[:2]
        s = 1920 / W
        cv2.imwrite(os.path.join(out_dir, f.replace(".jpg", "_full.jpg")),
                    draw(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cl, s),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Two native-resolution crops where the models disagree the most.
        zoom = 2.0 if W <= 1920 else 1.0
        cw, ch = int(1600 / zoom), int(900 / zoom)
        cands = []
        for y0 in range(0, H - ch + 1, ch // 2):
            for x0 in range(0, W - cw + 1, cw // 2):
                inside = [c for c in cl if x0 <= (c["box"][0] + c["box"][2]) / 2 < x0 + cw
                          and y0 <= (c["box"][1] + c["box"][3]) / 2 < y0 + ch]
                dis = sum(1 for c in inside if len(c["members"]) < len(MODELS))
                cands.append((dis, len(inside), x0, y0))
        cands.sort(reverse=True)
        picked = []
        for dis, n, x0, y0 in cands:
            if all(abs(x0 - px) >= cw or abs(y0 - py) >= ch for px, py in picked):
                picked.append((x0, y0))
            if len(picked) == 2:
                break
        for k, (x0, y0) in enumerate(picked):
            crop = img[y0:y0 + ch, x0:x0 + cw]
            if zoom != 1.0:
                crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(out_dir, f.replace(".jpg", f"_crop{k}.jpg")),
                        draw(crop, cl, zoom, (x0, y0)), [cv2.IMWRITE_JPEG_QUALITY, 92])

    tags = [t for t in ["YGO", "YG", "YO", "GO", "Y", "G", "O"] if all(ch in MODELS.values() for ch in t)]
    print(f"thresholds: {THRESH}")
    print(f"{'clip':8s} " + " ".join(f"{m[:6]:>6s}" for m in MODELS) + " | " + " ".join(f"{t:>4s}" for t in tags) + " | median box px")
    for clip in sorted(stats):
        st = stats[clip]
        print(f"{clip:8s} " + " ".join(f"{st['n_' + m]:6d}" for m in MODELS) + " | "
              + " ".join(f"{st[t]:4d}" for t in tags) + f" | {np.median(sizes[clip]):.0f}")
    for m in MODELS:
        print(m, preds[m]["meta"]["seconds_total"], "s for", len(frames), "frames")


if __name__ == "__main__":
    main()
