"""Export frames from the videos and pre-label them with OWLv2, Grounding DINO tiny and YOLO11x
(whole frame plus overlapping tiles). Runs locally and as a Kaggle script.

Usage: python labeling/prelabel.py --videos data/videos --out data/prelabels [--models owlv2_base ...]
       python labeling/prelabel.py --videos data/videos --frames-out data/frames   # only export the frames
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.ops import nms

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

TILE = 1024     # tile side fed to the model, px
OVERLAP = 256   # anything up to this size is whole in at least one tile
BATCH = int(os.environ.get("PRELABEL_BATCH", 8 if DEVICE == "cuda" else 1))  # tiles per forward pass

# Which frames to label, per clip.
#   step     - take every step-th frame (A, D, eval: 30 fps; B, C: 24 fps; eval_far: 25 fps)
#   scale    - resize before tiling so vehicles are a sensible size inside a 1024 px tile:
#              A is 1080p with ~13 px cars -> x2; eval has ~390 px cars -> x0.5
#   max_sec  - only the first seconds of the clip
CLIPS = {
    "train_A":  {"step": 15, "scale": 2.0},   # 2 fps
    "train_B":  {"step": 12, "scale": 1.0},   # 2 fps
    "train_C":  {"step": 12, "scale": 1.0},   # 2 fps
    "train_D":  {"step": 15, "scale": 1.0},   # 2 fps
    "eval":     {"step": 3,  "scale": 0.5},   # 10 fps, needed for time-to-first-detection
    "eval_far": {"step": 5,  "scale": 1.0, "max_sec": 15},  # 5 fps, first 15 s
}

# Low floors: keep everything that might matter, choose thresholds afterwards.
SCORE_FLOOR = {"owlv2_base": 0.08, "gdino_tiny": 0.15, "yolo11x": 0.05}


# ---------------------------------------------------------------- frames
def find_video(videos_dir, clip):
    """Accepts data/videos/<clip>/<id>.mp4 (local) or <dir>/<clip>.mp4 (Kaggle dataset)."""
    hits = glob.glob(os.path.join(videos_dir, clip, "*.mp4")) + glob.glob(os.path.join(videos_dir, f"{clip}.mp4"))
    return hits[0] if hits else None


def iter_frames(path, step, max_sec=None):
    """Yield (frame_index, image). Reads sequentially: seeking by index is not reliable across builds."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    last = int(max_sec * fps) if max_sec else None
    i = 0
    while True:
        if last is not None and i >= last:
            break
        if i % step == 0:
            ok, img = cap.read()
            if not ok:
                break
            yield i, img
        elif not cap.grab():
            break
        i += 1
    cap.release()


# ---------------------------------------------------------------- models
# Each loader returns detect(list_of_BGR_images, floor) -> [(boxes_xyxy, scores, labels), ...]
def load_owlv2_base():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    name = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(name)
    model = Owlv2ForObjectDetection.from_pretrained(name).to(DEVICE).eval()
    texts = ["a car", "a truck", "a bus", "a van"]

    def detect(images, floor):
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        inputs = proc(text=[texts] * len(rgb), images=rgb, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            o = model(**inputs)
        # OWLv2 pads each image to a square (bottom/right) before resizing.
        sizes = [(max(im.shape[:2]), max(im.shape[:2])) for im in rgb]
        res = proc.post_process_grounded_object_detection(
            o, threshold=floor, target_sizes=sizes, text_labels=[texts] * len(rgb))
        out = []
        for r in res:
            labels = r.get("text_labels", [texts[int(i)] for i in r["labels"]])
            out.append((r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy(), list(labels)))
        return out

    return detect


def load_gdino_tiny():
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    name = "IDEA-Research/grounding-dino-tiny"
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(DEVICE).eval()
    text = "car . truck . bus . van ."

    def detect(images, floor):
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        h, w = rgb[0].shape[:2]
        assert all(im.shape[:2] == (h, w) for im in rgb), "batch must be same-sized"
        short = min(max(h, w), 1024) if h == w else 800
        inputs = proc(images=rgb, text=[text] * len(rgb), return_tensors="pt",
                      size={"shortest_edge": short, "longest_edge": 1333}).to(DEVICE)
        with torch.no_grad():
            o = model(**inputs)
        res = proc.post_process_grounded_object_detection(
            o, inputs.input_ids, threshold=floor, text_threshold=floor, target_sizes=[(h, w)] * len(rgb))
        out = []
        for r in res:
            labels = r.get("text_labels", r.get("labels"))
            out.append((r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy(), list(labels)))
        return out

    return detect


def load_yolo11x():
    from ultralytics import YOLO

    model = YOLO("yolo11x.pt")
    keep = [2, 5, 7]  # COCO car, bus, truck (motorcycles left out on purpose)

    def detect(images, floor):
        out = []
        for im in images:
            r = model.predict(im, imgsz=min(max(im.shape[:2]), 1280), conf=floor, classes=keep,
                              device=DEVICE, verbose=False)[0]
            b = r.boxes
            out.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                        [model.names[int(c)] for c in b.cls.cpu().numpy()]))
        return out

    return detect


LOADERS = {"owlv2_base": load_owlv2_base, "gdino_tiny": load_gdino_tiny, "yolo11x": load_yolo11x}


# ---------------------------------------------------------------- tiling
def tile_origins(size, tile, overlap):
    if size <= tile:
        return [0]
    stride = tile - overlap
    return sorted(set(list(range(0, size - tile, stride)) + [size - tile]))


def detect_frame(detect, img, floor, scale=1.0):
    """Whole-frame pass + tiled pass, merged with NMS. Returns boxes in original pixels."""
    H0, W0 = img.shape[:2]
    if scale == 1.0:
        work = img
    else:
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        work = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)
    H, W = work.shape[:2]
    boxes, scores, labels, src = [], [], [], []

    # 1) whole frame: catches vehicles too big to fit inside the tile overlap
    b, s, l = detect([img], floor)[0]
    for bb, ss, ll in zip(b, s, l):
        if (bb[2] - bb[0]) * (bb[3] - bb[1]) > 0.3 * W0 * H0:
            continue  # "whole scene" boxes
        boxes.append(np.asarray(bb, dtype=np.float32)); scores.append(ss); labels.append(ll); src.append("full")

    # 2) tiles
    origins = [(x0, y0) for y0 in tile_origins(H, TILE, OVERLAP) for x0 in tile_origins(W, TILE, OVERLAP)]
    m = 3  # px margin for "touches the tile edge"
    for k in range(0, len(origins), BATCH):
        chunk = origins[k:k + BATCH]
        tiles = [work[y0:y0 + TILE, x0:x0 + TILE] for x0, y0 in chunk]
        for (x0, y0), t, (b, s, l) in zip(chunk, tiles, detect(tiles, floor)):
            th, tw = t.shape[:2]
            for bb, ss, ll in zip(b, s, l):
                x1, y1, x2, y2 = bb
                if (x2 - x1) * (y2 - y1) > 0.5 * tw * th:
                    continue
                # Cut by an inner tile edge -> a neighbouring tile (or the whole-frame
                # pass) has the complete object, so drop this fragment.
                if (x1 < m and x0 > 0) or (y1 < m and y0 > 0) or \
                   (x2 > tw - m and x0 + tw < W) or (y2 > th - m and y0 + th < H):
                    continue
                boxes.append(np.array([x1 + x0, y1 + y0, x2 + x0, y2 + y0], dtype=np.float32) / scale)
                scores.append(ss); labels.append(ll); src.append("tile")

    if not boxes:
        return []
    B = torch.tensor(np.stack(boxes), dtype=torch.float32)
    S = torch.tensor(np.array(scores), dtype=torch.float32)
    keep = nms(B, S, 0.5).tolist()
    return [[*[round(float(v), 1) for v in boxes[i]], round(float(scores[i]), 4), str(labels[i]), src[i]] for i in keep]


# ---------------------------------------------------------------- main
def main():
    on_kaggle = os.path.isdir("/kaggle/input")
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=None)
    ap.add_argument("--out", default="/kaggle/working/prelabels" if on_kaggle else "data/prelabels")
    ap.add_argument("--frames-out", default=None, help="only export the selected frames as JPEG and exit")
    ap.add_argument("--models", nargs="*", default=list(LOADERS))
    ap.add_argument("--clips", nargs="*", default=list(CLIPS))
    ap.add_argument("--limit", type=int, default=None, help="frames per clip (smoke test)")
    args = ap.parse_args()

    if args.videos is None:
        cands = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train_A.mp4", recursive=True)]
        args.videos = cands[0] if cands else "data/videos"
    print("device", DEVICE, "| videos", args.videos, "| out", args.frames_out or args.out, flush=True)

    videos = {c: find_video(args.videos, c) for c in args.clips}
    missing = [c for c, p in videos.items() if p is None]
    if missing:
        sys.exit(f"missing clips: {missing}")

    if args.frames_out:
        for clip in args.clips:
            cfg = CLIPS[clip]
            d = os.path.join(args.frames_out, clip)
            os.makedirs(d, exist_ok=True)
            n = 0
            for idx, img in iter_frames(videos[clip], cfg["step"], cfg.get("max_sec")):
                cv2.imwrite(os.path.join(d, f"{clip}_{idx:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                n += 1
                if args.limit and n >= args.limit:
                    break
            print(clip, n, "frames", flush=True)
        return

    failed = []
    for name in args.models:
        try:
            detect = LOADERS[name]()
            for clip in args.clips:
                cfg = CLIPS[clip]
                res, t0, size = {}, time.time(), None
                for idx, img in iter_frames(videos[clip], cfg["step"], cfg.get("max_sec")):
                    size = [img.shape[1], img.shape[0]]
                    res[f"{clip}_{idx:05d}"] = detect_frame(detect, img, SCORE_FLOOR[name], cfg["scale"])
                    if args.limit and len(res) >= args.limit:
                        break
                meta = {"model": name, "clip": clip, "device": DEVICE, "tile": TILE, "overlap": OVERLAP,
                        "image_size": size, "score_floor": SCORE_FLOOR[name], **cfg,
                        "frames": len(res), "seconds": round(time.time() - t0, 1)}
                d = os.path.join(args.out, name)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{clip}.json"), "w") as fh:
                    json.dump({"meta": meta, "frames": res}, fh)
                print(name, clip, meta["frames"], "frames",
                      sum(len(v) for v in res.values()), "boxes", meta["seconds"], "s", flush=True)
            del detect
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:  # keep the other models' results if one breaks
            import traceback
            traceback.print_exc()
            failed.append(f"{name}: {e!r}")
    if failed:
        print("FAILED:", failed, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
