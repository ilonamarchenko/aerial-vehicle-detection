"""Turn raw model detections into draft labels: OWLv2 boxes, each marked as confirmed by a second
model or not, after an automatic clean-up (rules and counts: docs/experiments.md, section 2).

Usage: python labeling/merge.py --prelabels data/prelabels --out data/labels_draft [--clips train_A ...]
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np

THR = {"owlv2_base": 0.20, "gdino_tiny": 0.30, "yolo11x": 0.25}
CLASSES = ["vehicle", "check_owl", "check_dino"]
TOP_DOWN = {"train_A", "train_D", "eval", "eval_far"}  # roughly one scale per frame
OVERSIZE = 4.0
SHOW_DINO_ONLY = False
# Clip D is a top-down junction full of motorcycles, which are not vehicles here.
#   owl_only_thr: of 52 sampled OWLv2-only boxes scoring below 0.30, 2 were vehicles.
#   min_area: boxes smaller than 0.45x the frame's median confirmed box area were
#             motorcycles in the sample, whether or not a second model agreed.
#
# The far eval clip is shot in low sun: every car drags a hard shadow to its upper left
# and the models box car + shadow together, which roughly doubles the box of a car driving
# left-right. OWLv2 usually also has a lower-scoring box of the car alone. "shadow" names
# the two box sides the shadow falls on: if such an inner box shares the other two sides
# with the big one, it replaces it. Dark cars do not get an inner box and are fixed by hand.
CLIP_RULES = {
    "train_D": {"owl_only_thr": 0.30, "min_area": 0.45},
    "eval_far": {"shadow": ("left", "top")},
}
TIGHT_FLOOR = 0.10  # lowest OWLv2 score for a car-without-shadow box


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def inside(a, b):
    """Share of box a that lies inside box b."""
    return inter(a, b) / area(a) if area(a) > 0 else 0.0


def tighten(box, candidates, shadow):
    """Swap a car + shadow box for OWLv2's box of the car alone, if it has one."""
    w, h = box[2] - box[0], box[3] - box[1]
    best = None
    for c in candidates:
        if not (0.25 <= area(c) / area(box) <= 0.8 and inside(c, box) >= 0.9):
            continue
        move = {"left": (c[0] - box[0]) / w, "right": (box[2] - c[2]) / w,
                "top": (c[1] - box[1]) / h, "bottom": (box[3] - c[3]) / h}
        if any(abs(v) > 0.12 for side, v in move.items() if side not in shadow):
            continue  # a side the shadow cannot be on has moved: this is a part of the car, not the car
        if min(move[s] for s in shadow) > 0.35:
            continue  # shrunk a lot on both shadow sides: half a car
        if best is None or c[4] > best[4]:
            best = c
    return best


def merge_frame(owl, dino, yolo, top_down, rules=None):
    rules = rules or {}
    stats = Counter()
    owl_low = [b[:5] for b in owl if TIGHT_FLOOR <= b[4]]
    owl = [b[:5] for b in owl if b[4] >= THR["owlv2_base"]]
    dino = [b[:5] for b in dino if b[4] >= THR["gdino_tiny"]]
    yolo = [b[:5] for b in yolo if b[4] >= THR["yolo11x"]]

    confirmed = [any(iou(o, x) >= 0.5 for x in dino + yolo) for o in owl]
    dino_only = [d for d in dino if not any(iou(d, o) >= 0.5 for o in owl)]
    conf_boxes = [o for o, c in zip(owl, confirmed) if c]
    cap = None
    if top_down and len(conf_boxes) >= 3:
        cap = OVERSIZE * float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in conf_boxes]))

    min_area = None
    if rules.get("min_area") and len(conf_boxes) >= 3:
        min_area = rules["min_area"] * float(np.median([area(b) for b in conf_boxes]))
    owl_only_thr = rules.get("owl_only_thr", THR["owlv2_base"])

    def auto_drop(b):
        if any(area(c) >= 1.5 * area(b) and inside(b, c) >= 0.85 for c in conf_boxes):
            return "part_of_vehicle"
        if sum(inside(c, b) >= 0.85 for c in conf_boxes) >= 2:
            return "group_box"
        if cap is not None and max(b[2] - b[0], b[3] - b[1]) > cap:
            return "oversize"
        return None

    out = []
    for o, c in zip(owl, confirmed):
        if min_area is not None and area(o) < min_area:
            stats["dropped_undersize"] += 1
            continue
        if c:
            out.append((0, o)); stats["vehicle"] += 1
            continue
        why = auto_drop(o)
        if why is None and o[4] < owl_only_thr:
            why = "low_score"
        if why:
            stats[f"dropped_{why}"] += 1
        else:
            out.append((1, o)); stats["check_owl"] += 1
    for d in dino_only:
        why = auto_drop(d) if SHOW_DINO_ONLY else "dino_only"
        if why:
            stats[f"dropped_{why}"] += 1
        else:
            out.append((2, d)); stats["check_dino"] += 1

    if rules.get("shadow"):
        for k, (cls, b) in enumerate(out):
            t = tighten(b, owl_low, rules["shadow"])
            if t is not None:
                out[k] = (cls, [*t[:4], b[4]]); stats["tightened"] += 1
        # The inner box may already be in the list as a red box of its own: keep one copy.
        # (Added after the far clip was imported; its 16 twin boxes are removed in ls_export.py.)
        uniq = []
        for cls, b in sorted(out, key=lambda x: x[0]):
            if any(iou(b, u) >= 0.9 for _, u in uniq):
                stats["dropped_twin"] += 1
            else:
                uniq.append((cls, b))
        out = uniq
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prelabels", default="data/prelabels")
    ap.add_argument("--out", default="data/labels_draft")
    ap.add_argument("--clips", nargs="*", default=None, help="only (re)build these clips; others keep their draft")
    args = ap.parse_args()

    sum_path = os.path.join(args.out, "summary.json")
    summary = json.load(open(sum_path))["clips"] if os.path.exists(sum_path) else {}
    for path in sorted(glob.glob(os.path.join(args.prelabels, "owlv2_base", "*.json"))):
        clip = os.path.basename(path)[:-5]
        if args.clips and clip not in args.clips:
            continue
        owl = json.load(open(path))
        W, H = owl["meta"]["image_size"]

        def other(model):
            p = os.path.join(args.prelabels, model, f"{clip}.json")
            return json.load(open(p))["frames"] if os.path.exists(p) else {}

        dino, yolo = other("gdino_tiny"), other("yolo11x")
        d = os.path.join(args.out, clip)
        os.makedirs(d, exist_ok=True)
        total = Counter()
        for frame, boxes in owl["frames"].items():
            merged, stats = merge_frame(boxes, dino.get(frame, []), yolo.get(frame, []), clip in TOP_DOWN, CLIP_RULES.get(clip))
            total.update(stats)
            with open(os.path.join(d, f"{frame}.txt"), "w") as fh:
                for cls, b in merged:
                    x1, y1, x2, y2 = [float(v) for v in b[:4]]
                    x1, x2 = max(0.0, x1), min(float(W), x2)
                    y1, y2 = max(0.0, y1), min(float(H), y2)
                    fh.write(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f} {b[4]:.3f}\n")
        summary[clip] = {"frames": len(owl["frames"]), "image_size": [W, H], **dict(total)}

    with open(os.path.join(args.out, "classes.txt"), "w") as fh:
        fh.write("\n".join(CLASSES) + "\n")
    with open(sum_path, "w") as fh:
        json.dump({"thresholds": THR, "clip_rules": CLIP_RULES, "clips": summary}, fh, indent=1)

    cols = ["frames", "vehicle", "check_owl", "dropped_part_of_vehicle", "dropped_group_box", "dropped_oversize",
            "dropped_undersize", "dropped_low_score", "dropped_dino_only", "tightened"]
    print(f"{'clip':9s} " + " ".join(f"{c.replace('dropped_', 'x_')[:11]:>11s}" for c in cols))
    for clip, s in summary.items():
        print(f"{clip:9s} " + " ".join(f"{s.get(c, 0):11d}" for c in cols))


if __name__ == "__main__":
    main()
