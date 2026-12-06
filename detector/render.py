"""Draw eval frames with ground truth and predictions, or run the detector over a video.
Thick green = ground truth, grey = ignore, orange = hit, red = false alarm; the label is the estimated distance.

Usage:
  python detector/render.py frames --clip eval --predictions results/predictions_eval.json --full-long-side 3840 --out results/frames
  python detector/render.py video --video data/videos/eval/32179597.mp4 --out results/eval_demo.mp4
"""
import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import distance_m, match, read_labels
from predict import load, predict_frame

GREEN, GREY, ORANGE, RED, WHITE = (60, 220, 60), (160, 160, 160), (0, 165, 255), (40, 40, 255), (255, 255, 255)


def draw(img, box, colour, text=None, thick=2, s=1.0):
    """Box given in pixels of the original frame, drawn on an image that was resized by s."""
    x1, y1, x2, y2 = [int(round(v * s)) for v in box[:4]]
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick)
    if text:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        y = y1 - 3 if y1 - th - 5 > 0 else y2 + th + 3
        cv2.rectangle(img, (x1, y - th - 2), (x1 + tw + 2, y + 2), colour, -1)
        cv2.putText(img, text, (x1 + 1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)


def frames(args):
    op = json.load(open(args.operating_point))
    preds = json.load(open(args.predictions))["frames"]
    names = sorted(preds)
    picks = [names[round(k * (len(names) - 1) / (args.count + 1))] for k in range(1, args.count + 1)]
    os.makedirs(args.out, exist_ok=True)
    for n in picks:
        img = cv2.imread(os.path.join(args.frames, args.clip, n + ".jpg"))
        h, w = img.shape[:2]
        labels = read_labels(os.path.join(args.labels, args.clip, n + ".txt"), w, h)
        vehicles, ignore = [b[1:] for b in labels if b[0] == 0], [b[1:] for b in labels if b[0] == 1]
        found = [d for d in preds[n] if d[4] >= op["conf"]]
        s = min(1.0, args.max_side / max(h, w))
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for b in ignore:
            draw(img, b, GREY, thick=1, s=s)
        for b in vehicles:
            draw(img, b, GREEN, thick=4, s=s)
        for d, hit in zip(found, match(vehicles, ignore, found)):
            if hit != -2:
                draw(img, d, ORANGE if hit >= 0 else RED, f"{distance_m(d, args.full_long_side):.0f} m", 2, s)
        out = os.path.join(args.out, n + ".jpg")
        cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out)


def video(args):
    op = json.load(open(args.operating_point))
    model = load(args.weights)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    roi = args.roi
    writer, i = None, 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.seconds and i >= args.seconds * fps):
            break
        full = max(frame.shape[:2])
        if roi:
            frame = frame[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
        h, w = frame.shape[:2]
        boxes = predict_frame(model, frame, op["sizes"], full)
        s = min(1.0, args.max_side / max(h, w))
        small = cv2.resize(frame, (int(w * s) // 2 * 2, int(h * s) // 2 * 2), interpolation=cv2.INTER_AREA)
        for d in boxes[boxes[:, 4] >= op["conf"]]:
            draw(small, d, ORANGE, f"{distance_m(d, full):.0f} m", 2, s)
        cv2.putText(small, f"{i / fps:5.1f} s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        if writer is None:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"avc1"), fps, (small.shape[1], small.shape[0]))
        writer.write(small)
        i += 1
    writer.release()
    print(f"{i} frames -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--clip", required=True)
    f.add_argument("--predictions", required=True)
    f.add_argument("--frames", default="data/frames")
    f.add_argument("--labels", default="data/labels_final")
    f.add_argument("--full-long-side", type=int, required=True)
    f.add_argument("--count", type=int, default=3)
    v = sub.add_parser("video")
    v.add_argument("--video", required=True)
    v.add_argument("--weights", default="weights/yolo11-p34.pt")
    v.add_argument("--roi", type=int, nargs=4, default=None, help="x y w h: run on this window of the frame only")
    v.add_argument("--seconds", type=float, default=None)
    for p in (f, v):
        p.add_argument("--operating-point", default="results/operating_point.json")
        p.add_argument("--out", required=True)
        p.add_argument("--max-side", type=int, default=1280)
    args = ap.parse_args()
    frames(args) if args.what == "frames" else video(args)


if __name__ == "__main__":
    main()
