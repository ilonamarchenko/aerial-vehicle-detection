"""Run the detector on whole frames: the frame is resized so that its long side equals each value
of --sizes, and the boxes of all passes are merged with one NMS.

Usage: python detector/predict.py --weights weights/yolo11-p34.pt --frames data/frames/eval --out runs/pred_eval.json
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

CONF_FLOOR = 0.01   # keep low-score boxes: the operating threshold is applied later
NMS_IOU = 0.6
PAD = 32


def load(weights):
    return YOLO(weights, task="detect")


def predict_frame(model, img, sizes, full_long_side=None, device="cpu"):
    """Boxes of one BGR frame as an array of [x1, y1, x2, y2, score] in pixels of `img`."""
    h, w = img.shape[:2]
    long_side = full_long_side or max(h, w)
    out = []
    for size in sizes:
        s = size / long_side
        small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                           interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        sh, sw = small.shape[:2]
        ph, pw = -sh % PAD, -sw % PAD
        if ph or pw:
            small = cv2.copyMakeBorder(small, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        r = model.predict(small, imgsz=(sh + ph, sw + pw), conf=CONF_FLOOR, iou=NMS_IOU, max_det=1000,
                          device=device, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy() / s
        out.append(np.concatenate([b, r.boxes.conf.cpu().numpy()[:, None]], axis=1))
    out = np.concatenate(out) if out else np.zeros((0, 5))
    if len(sizes) > 1 and len(out):
        keep = nms(torch.from_numpy(out[:, :4]).float(), torch.from_numpy(out[:, 4]).float(), NMS_IOU).numpy()
        out = out[keep]
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out[np.argsort(-out[:, 4])]


def predict_folder(model, frames_dir, sizes, full_long_side=None, names=None, device="cpu"):
    """{frame name: [[x1, y1, x2, y2, score], ...]} and the mean time per frame in ms."""
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if names is not None:
        paths = [p for p in paths if os.path.basename(p)[:-4] in names]
    preds, spent = {}, 0.0
    for k, p in enumerate(paths):
        img = cv2.imread(p)
        t0 = time.perf_counter()
        boxes = predict_frame(model, img, sizes, full_long_side, device)
        if k:  # the first call includes model warm-up
            spent += time.perf_counter() - t0
        preds[os.path.basename(p)[:-4]] = [[round(float(v), 2) for v in b[:4]] + [round(float(b[4]), 4)] for b in boxes]
    return preds, 1000 * spent / max(1, len(paths) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolo11-p34.pt")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1280])
    ap.add_argument("--full-long-side", type=int, default=None, help="long side of the full frame if --frames holds crops")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    preds, ms = predict_folder(load(args.weights), args.frames, args.sizes, args.full_long_side, device=args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"sizes": args.sizes, "ms_per_frame": round(ms, 1), "frames": preds}, fh)
    print(f"{len(preds)} frames, {sum(len(v) for v in preds.values())} boxes, {ms:.0f} ms per frame -> {args.out}")


if __name__ == "__main__":
    main()
