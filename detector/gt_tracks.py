"""Link the ground-truth boxes of the eval clips into vehicle tracks (optical flow between labelled
frames), needed for time to first detection. Uses only the labels and the video, no detector.

Usage: python detector/gt_tracks.py --videos data/videos --labels data/labels_final
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# clip -> video folder, window of the frame that was labelled (x, y, w, h) or None, flow scale
CLIPS = {
    "eval": {"video": "eval", "roi": None, "flow_scale": 0.25},
    "eval_far_roi": {"video": "eval_far", "roi": (1088, 540, 1920, 1080), "flow_scale": 1.0},
}
MIN_IOU = 0.1
NEAR = 0.75
MOVING_PX = 3.0   # a point that moved this much more than the background belongs to a moving car
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))


def read_boxes(path, w, h):
    out = []
    for line in open(path):
        c, cx, cy, bw, bh = line.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    return np.array(out, dtype=np.float32).reshape(-1, 4)


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda v: (v[:, 2] - v[:, 0]) * (v[:, 3] - v[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def seed_points(gray, boxes):
    """Corner points inside every box (a 3x3 grid if the box has no corners) plus points on the
    background. Returns the points and the index of their box (-1 = background)."""
    pts, owner = [], []
    free = np.full(gray.shape, 255, np.uint8)
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        a, b = max(0, int(x1)), max(0, int(y1))
        patch = gray[b:int(np.ceil(y2)), a:int(np.ceil(x2))]
        free[max(0, b - 5):int(y2) + 5, max(0, a - 5):int(x2) + 5] = 0
        found = cv2.goodFeaturesToTrack(patch, maxCorners=40, qualityLevel=0.01, minDistance=2) if patch.size else None
        if found is None:
            found = np.array([[[(x2 - x1) * i / 4, (y2 - y1) * j / 4]] for i in (1, 2, 3) for j in (1, 2, 3)], dtype=np.float32)
        for p in found.reshape(-1, 2):
            pts.append([p[0] + a, p[1] + b]); owner.append(k)
    ground = cv2.goodFeaturesToTrack(gray, maxCorners=300, qualityLevel=0.01, minDistance=15, mask=free)
    for p in (ground.reshape(-1, 2) if ground is not None else []):
        pts.append([p[0], p[1]]); owner.append(-1)
    return np.array(pts, dtype=np.float32).reshape(-1, 1, 2), np.array(owner)


def shifts(pts, start, owner, n_boxes):
    """Shift of every box, in pixels of the flow image."""
    move = (pts - start).reshape(-1, 2)
    ground = np.median(move[owner == -1], axis=0) if (owner == -1).any() else np.zeros(2)
    out = np.tile(ground, (n_boxes, 1))
    for k in range(n_boxes):
        mine = move[owner == k]
        moving = mine[np.linalg.norm(mine - ground, axis=1) > MOVING_PX] if len(mine) else mine
        if len(moving) >= 3:
            out[k] = np.median(moving, axis=0)
    return out


def track_clip(video, labels_dir, clip, roi, fs):
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(labels_dir, clip, "*.txt")))
    index = {int(n.split("_")[-1]): n for n in names}
    cap = cv2.VideoCapture(video)
    tracks, next_id = {}, 0
    prev_gray = pts = owner = start = boxes = ids = None
    for i in range(max(index) + 1):
        ok, frame = cap.read()
        assert ok, (video, i)
        if roi:
            frame = frame[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if fs != 1:
            gray = cv2.resize(gray, None, fx=fs, fy=fs, interpolation=cv2.INTER_AREA)
        if pts is not None and len(pts):
            new, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **LK)
            alive = status.ravel() == 1
            pts, owner, start = new[alive], owner[alive], start[alive]
        prev_gray = gray
        if i not in index:
            continue
        now = read_boxes(os.path.join(labels_dir, clip, index[i] + ".txt"), w, h)
        now_ids = [-1] * len(now)
        if boxes is not None and len(boxes) and len(now):
            d = shifts(pts, start, owner, len(boxes)) / fs
            moved = boxes + np.concatenate([d, d], axis=1).astype(np.float32)
            m = iou_matrix(moved, now)
            used = set()
            for a, b in zip(*linear_sum_assignment(-m)):
                if m[a, b] >= MIN_IOU:
                    now_ids[b] = ids[a]; used.add(a)
            # second chance for what is left (dark cars in shadow, cars coming out from under a bridge):
            # the nearest free box, if its centre is within NEAR car lengths of where the box was expected
            centre = lambda v: np.stack([(v[:, 0] + v[:, 2]) / 2, (v[:, 1] + v[:, 3]) / 2], axis=1)
            dist = np.linalg.norm(centre(moved)[:, None] - centre(now)[None], axis=2)
            dist[list(used)] = np.inf
            dist[:, [b for b in range(len(now)) if now_ids[b] >= 0]] = np.inf
            while np.isfinite(dist).any():
                a, b = np.unravel_index(np.argmin(dist), dist.shape)
                if dist[a, b] > NEAR * max(now[b, 2] - now[b, 0], now[b, 3] - now[b, 1]):
                    break
                now_ids[b] = ids[a]
                dist[a], dist[:, b] = np.inf, np.inf
        for k in range(len(now)):
            if now_ids[k] < 0:
                now_ids[k] = next_id; next_id += 1
        tracks[index[i]] = now_ids
        boxes, ids = now, now_ids
        pts, owner = seed_points(gray, now * fs)
        start = pts.copy()
    cap.release()
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/videos")
    ap.add_argument("--labels", default="data/labels_final")
    args = ap.parse_args()
    for clip, cfg in CLIPS.items():
        video = glob.glob(os.path.join(args.videos, cfg["video"], "*.mp4"))[0]
        tracks = track_clip(video, args.labels, clip, cfg["roi"], cfg["flow_scale"])
        with open(os.path.join(args.labels, f"tracks_{clip}.json"), "w") as fh:
            json.dump(tracks, fh)
        lengths = np.bincount([t for ids in tracks.values() for t in ids])
        print(f"{clip}: {len(tracks)} frames, {len(lengths)} tracks, boxes per track median {np.median(lengths):.0f}, "
              f"tracks seen in one frame only {int((lengths == 1).sum())}")


if __name__ == "__main__":
    main()
