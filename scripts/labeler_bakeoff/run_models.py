"""Run the candidate labelling models (yolo11x, gdino_tiny, owlv2_base) on the comparison frames.

Usage: python scripts/labeler_bakeoff/run_models.py data/bakeoff/frames data/bakeoff/preds [model ...]
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.ops import nms

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

TILE = 1024      # tile side fed to the model, px
OVERLAP = 256    # anything up to this size is whole in at least one tile
# Clip A is 1080p with ~13 px cars: upscale it 2x before tiling.
UPSCALE = {"train_A": 2.0}

# Low floors: keep everything that might matter, pick thresholds afterwards.
SCORE_FLOOR = {"yolo11x": 0.05, "gdino_tiny": 0.15, "owlv2_base": 0.08}


# ---------------------------------------------------------------- models
def load_yolo11x():
    from ultralytics import YOLO

    model = YOLO("yolo11x.pt")
    keep = [2, 5, 7]  # COCO car, bus, truck (motorcycles left out on purpose)

    def detect(images, floor):
        out = []
        for im in images:
            r = model.predict(im, imgsz=max(im.shape[:2]) if max(im.shape[:2]) <= 1280 else 1280,
                              conf=floor, classes=keep, device=DEVICE, verbose=False)[0]
            b = r.boxes
            out.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                        [model.names[int(c)] for c in b.cls.cpu().numpy()]))
        return out

    return detect


def load_gdino_tiny():
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    # Swin-T checkpoint: trained on O365 + GoldG + Cap4M only (no aerial sets).
    name = "IDEA-Research/grounding-dino-tiny"
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(DEVICE).eval()
    text = "car . truck . bus . van ."

    def detect(images, floor):
        out = []
        for im in images:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            short = min(max(h, w), 1024) if h == w else 800
            inputs = proc(images=rgb, text=text, return_tensors="pt",
                          size={"shortest_edge": short, "longest_edge": 1333}).to(DEVICE)
            with torch.no_grad():
                o = model(**inputs)
            r = proc.post_process_grounded_object_detection(
                o, inputs.input_ids, threshold=floor, text_threshold=floor, target_sizes=[(h, w)])[0]
            labels = r.get("text_labels", r.get("labels"))
            out.append((r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), list(labels)))
        return out

    return detect


def load_owlv2_base():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    name = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(name)
    model = Owlv2ForObjectDetection.from_pretrained(name).to(DEVICE).eval()
    texts = ["a car", "a truck", "a bus", "a van"]

    def detect(images, floor):
        out = []
        for im in images:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            inputs = proc(text=[texts], images=rgb, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                o = model(**inputs)
            # OWLv2 pads the image to a square (bottom/right) before resizing.
            side = max(h, w)
            r = proc.post_process_grounded_object_detection(
                o, threshold=floor, target_sizes=[(side, side)], text_labels=[texts])[0]
            labels = r.get("text_labels", [texts[int(i)] for i in r["labels"]])
            out.append((r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), list(labels)))
        return out

    return detect


LOADERS = {"yolo11x": load_yolo11x, "gdino_tiny": load_gdino_tiny, "owlv2_base": load_owlv2_base}


# ---------------------------------------------------------------- tiling
def tile_origins(size, tile, overlap):
    if size <= tile:
        return [0]
    stride = tile - overlap
    xs = list(range(0, size - tile, stride)) + [size - tile]
    return sorted(set(xs))


def detect_frame(detect, img, floor, upscale=1.0):
    """Full-frame pass + tiled pass, merged with NMS. Boxes in original pixels."""
    H0, W0 = img.shape[:2]
    work = img if upscale == 1.0 else cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    H, W = work.shape[:2]
    boxes, scores, labels, src = [], [], [], []

    # 1) whole frame: catches vehicles too big to fit the tile overlap
    b, s, l = detect([img], floor)[0]
    for bb, ss, ll in zip(b, s, l):
        if (bb[2] - bb[0]) * (bb[3] - bb[1]) > 0.3 * W0 * H0:
            continue  # "whole scene" boxes
        boxes.append(bb); scores.append(ss); labels.append(ll); src.append("full")

    # 2) tiles
    m = 3  # px margin for "touches the tile edge"
    for y0 in tile_origins(H, TILE, OVERLAP):
        for x0 in tile_origins(W, TILE, OVERLAP):
            t = work[y0:y0 + TILE, x0:x0 + TILE]
            th, tw = t.shape[:2]
            b, s, l = detect([t], floor)[0]
            for bb, ss, ll in zip(b, s, l):
                x1, y1, x2, y2 = bb
                if (x2 - x1) * (y2 - y1) > 0.5 * tw * th:
                    continue
                # cut by an inner tile edge -> the neighbouring tile (or the
                # full-frame pass) has the whole object, drop this fragment
                if (x1 < m and x0 > 0) or (y1 < m and y0 > 0) or \
                   (x2 > tw - m and x0 + tw < W) or (y2 > th - m and y0 + th < H):
                    continue
                boxes.append(np.array([x1 + x0, y1 + y0, x2 + x0, y2 + y0]) / upscale)
                scores.append(ss); labels.append(ll); src.append("tile")

    if not boxes:
        return []
    B = torch.tensor(np.stack(boxes), dtype=torch.float32)
    S = torch.tensor(np.array(scores), dtype=torch.float32)
    keep = nms(B, S, 0.5).tolist()
    return [[*[round(float(v), 1) for v in boxes[i]], round(float(scores[i]), 4), str(labels[i]), src[i]] for i in keep]


def main():
    frames_dir, out_dir = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or list(LOADERS)
    os.makedirs(out_dir, exist_ok=True)
    frames = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    for name in names:
        detect = LOADERS[name]()
        res, t0 = {}, time.time()
        for f in frames:
            img = cv2.imread(f)
            clip = "_".join(os.path.basename(f).split("_")[:2])
            t1 = time.time()
            res[os.path.basename(f)] = detect_frame(detect, img, SCORE_FLOOR[name], UPSCALE.get(clip, 1.0))
            print(f"{name} {os.path.basename(f)} {len(res[os.path.basename(f)])} boxes {time.time() - t1:.1f}s", flush=True)
        meta = {"model": name, "device": DEVICE, "tile": TILE, "overlap": OVERLAP, "upscale": UPSCALE,
                "score_floor": SCORE_FLOOR[name], "seconds_total": round(time.time() - t0, 1)}
        with open(os.path.join(out_dir, f"{name}.json"), "w") as fh:
            json.dump({"meta": meta, "frames": res}, fh)
        print(name, "done", meta["seconds_total"], "s", flush=True)
        del detect
        if DEVICE == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
