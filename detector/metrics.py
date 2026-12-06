"""Distance from box size, ground-truth matching and the per-band metrics of the task.
Imported by the other detector scripts; the assumptions are stated in README section 4.
"""
import math

import numpy as np

CAR_LENGTH_M = 4.5
HFOV_DEG = 73.0
BANDS = {"0-200 m": (0.0, 200.0), "200-400 m": (200.0, 400.0), "beyond 400 m": (400.0, float("inf"))}
IOU_HIT = 0.5
IGNORE_COVER = 0.5


def distance_m(box, full_long_side, hfov=HFOV_DEG):
    focal = full_long_side / 2 / math.tan(math.radians(hfov) / 2)
    return CAR_LENGTH_M * focal / max(box[2] - box[0], box[3] - box[1], 1e-6)


def band_of(box, full_long_side, hfov=HFOV_DEG):
    d = distance_m(box, full_long_side, hfov)
    return next(name for name, (lo, hi) in BANDS.items() if lo <= d < hi)


def read_labels(path, w, h):
    """Label file -> list of (class, x1, y1, x2, y2) in pixels. Class 0 = vehicle, 1 = ignore."""
    out = []
    for line in open(path):
        c, cx, cy, bw, bh = line.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append((int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a):
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def match(vehicles, ignore, dets):
    """One entry per detection (sorted by score, best first): the index of the vehicle it hits,
    -1 for a false alarm, -2 if it lies on an ignore box."""
    taken, out = set(), []
    for d in dets:
        best, hit = 0.0, -1
        for k, g in enumerate(vehicles):
            if k in taken:
                continue
            i = _inter(d, g)
            v = i / (_area(d) + _area(g) - i + 1e-9)
            if v > best:
                best, hit = v, k
        if best >= IOU_HIT:
            taken.add(hit)
            out.append(hit)
        elif any(_inter(d, g) >= IGNORE_COVER * _area(d) for g in ignore):
            out.append(-2)
        else:
            out.append(-1)
    return out


def score_clip(labels, preds, full_long_side, hfov=HFOV_DEG, tracks=None, fps=None):
    """Match every frame of one clip.

    labels  {frame name: list from read_labels}
    preds   {frame name: [[x1, y1, x2, y2, score], ...]}
    tracks  {frame name: [track id per label line]} or None
    Returns (dets, gts):
      dets  one dict per detection that counts: score, hit (bool), band
      gts   one dict per ground-truth vehicle: band, score of the detection that hit it (-1 = none),
            track id, time in seconds
    """
    dets, gts = [], []
    for name, boxes in labels.items():
        assert tracks is None or len(tracks[name]) == len(boxes), f"{name}: tracks are out of date, run gt_tracks.py"
        vehicles = [(k, b[1:]) for k, b in enumerate(boxes) if b[0] == 0]
        ignore = [b[1:] for b in boxes if b[0] == 1]
        found = sorted(preds.get(name, []), key=lambda d: -d[4])
        hits = match([v for _, v in vehicles], ignore, found)
        got = {h: d[4] for h, d in zip(hits, found) if h >= 0}
        for h, d in zip(hits, found):
            if h == -2:
                continue
            band = band_of(vehicles[h][1], full_long_side, hfov) if h >= 0 else band_of(d, full_long_side, hfov)
            dets.append({"score": d[4], "hit": h >= 0, "band": band})
        for j, (line, v) in enumerate(vehicles):
            gts.append({"band": band_of(v, full_long_side, hfov), "score": got.get(j, -1.0),
                        "distance": distance_m(v, full_long_side, hfov),
                        "track": None if tracks is None else tracks[name][line],
                        "time": None if fps is None else int(name.split("_")[-1]) / fps})
    return dets, gts


def average_precision(dets, n_gt):
    """Area under the precision-recall curve (precision made monotonic, all points)."""
    if not dets or not n_gt:
        return 0.0
    order = sorted(dets, key=lambda d: -d["score"])
    tp = np.cumsum([d["hit"] for d in order])
    fp = np.cumsum([not d["hit"] for d in order])
    recall = np.concatenate([[0.0], tp / n_gt, [tp[-1] / n_gt]])
    precision = np.concatenate([[1.0], tp / (tp + fp), [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def best_f1(dets, n_gt):
    """Score threshold with the highest F1 and that F1."""
    order = sorted(dets, key=lambda d: -d["score"])
    tp = np.cumsum([d["hit"] for d in order])
    fp = np.cumsum([not d["hit"] for d in order])
    f1 = 2 * tp / (2 * tp + fp + (n_gt - tp))
    k = int(np.argmax(f1))
    return order[k]["score"], float(f1[k])


def first_detection(gts, conf):
    """Time to first detection per vehicle track: seconds from the first frame a vehicle is in the
    ground truth to the first frame it is detected. Returns {band: (list of times, tracks never detected)}.
    A track belongs to the band of its median distance."""
    by_track = {}
    for g in gts:
        by_track.setdefault(g["track"], []).append(g)
    out = {b: ([], 0) for b in BANDS}
    for boxes in by_track.values():
        d = float(np.median([g["distance"] for g in boxes]))
        band = next(name for name, (lo, hi) in BANDS.items() if lo <= d < hi)
        seen = [g["time"] for g in boxes if g["score"] >= conf]
        times, never = out[band]
        if seen:
            times.append(min(seen) - min(g["time"] for g in boxes))
        else:
            never += 1
        out[band] = (times, never)
    return out


def band_table(dets, gts, conf, n_frames):
    """The four metrics of the task for every band, at score threshold `conf`."""
    rows = {}
    ttfd = first_detection(gts, conf) if gts and gts[0]["track"] is not None else None
    for band in BANDS:
        tp = sum(1 for g in gts if g["band"] == band and g["score"] >= conf)
        fn = sum(1 for g in gts if g["band"] == band and g["score"] < conf)
        fp = sum(1 for d in dets if d["band"] == band and not d["hit"] and d["score"] >= conf)
        row = {"vehicles": tp + fn, "TP": tp, "FN": fn, "FP": fp, "frames": n_frames,
               "detection_rate": tp / (tp + fn) if tp + fn else None,
               "precision": tp / (tp + fp) if tp + fp else None,
               "false_alarms_per_min": fp * 60 / n_frames if n_frames else None,
               "ap50": average_precision([d for d in dets if d["band"] == band], tp + fn)}
        if ttfd is not None:
            times, never = ttfd[band]
            row.update(tracks=len(times) + never, tracks_never_detected=never,
                       first_detection_mean_s=float(np.mean(times)) if times else None,
                       first_detection_median_s=float(np.median(times)) if times else None,
                       first_detection_max_s=float(np.max(times)) if times else None)
        rows[band] = row
    return rows
