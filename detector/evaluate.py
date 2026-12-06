"""Measure the detector on the eval clips at the operating point chosen on training data.
Writes metrics.json, metrics.md and predictions_<clip>.json into --out.

Usage: python detector/evaluate.py --weights weights/yolo11-p34.pt --operating-point results/operating_point.json --out results
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import BANDS, HFOV_DEG, average_precision, band_table, read_labels, score_clip
from predict import load, predict_folder

import cv2

# long side of the full video frame the labelled frames were cut from, and the video frame rate
CLIPS = {
    "eval": {"full_long_side": 3840, "fps": 30.0,
             "what": "eval clip, Pexels 32179597: every 3rd frame (10 per second), whole frame"},
    "eval_far_roi": {"full_long_side": 4096, "fps": 25.0,
                     "what": "extra clip for 200-400 m, Pexels 5356780: every 10th frame (2.5 per second) of the "
                             "first 15 s, centre 1920x1080 window of the 4096x2160 frame"},
}
OTHER_FOV = [66.0, 78.0]   # how much the band split depends on the field-of-view assumption


def fmt(v, digits=2):
    return "–" if v is None else f"{v:.{digits}f}"


def table_md(rows, title):
    bands = [b for b in BANDS if b != "beyond 400 m"]
    out = [f"**{title}**", "", "| Metric | " + " | ".join(bands) + " |", "|---|" + "---|" * len(bands)]
    line = lambda name, f: out.append(f"| {name} | " + " | ".join(f(rows[b]) for b in bands) + " |")
    line("Ground-truth vehicles (boxes)", lambda r: str(r["vehicles"]))
    line("Detection rate, TP / (TP + FN)", lambda r: fmt(r["detection_rate"]))
    line("Precision, TP / (TP + FP)", lambda r: fmt(r["precision"]))
    line("False alarms / min, FP × 60 / N_frames", lambda r: fmt(r["false_alarms_per_min"], 1))
    if "tracks" in rows[bands[0]]:
        line("Time to first detection, mean (s)", lambda r: fmt(r["first_detection_mean_s"]))
        line("Vehicles (tracks) / never detected", lambda r: f"{r['tracks']} / {r['tracks_never_detected']}")
    line("AP@0.5", lambda r: fmt(r["ap50"], 3) if r["vehicles"] else "–")
    far = rows["beyond 400 m"]
    out += ["", f"N_frames = {rows[bands[0]]['frames']}. Boxes that would be beyond 400 m by their size: "
                f"{far['vehicles']} ground-truth vehicles, {far['FP']} false alarms.", ""]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolo11-p34.pt")
    ap.add_argument("--operating-point", default="results/operating_point.json")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--labels", default="data/labels_final")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    op = json.load(open(args.operating_point))
    sizes, conf = op["sizes"], op["conf"]
    model = load(args.weights)
    os.makedirs(args.out, exist_ok=True)

    data = {}
    for clip, cfg in CLIPS.items():
        names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.labels, clip, "*.txt")))
        h, w = cv2.imread(os.path.join(args.frames, clip, names[0] + ".jpg")).shape[:2]
        labels = {n: read_labels(os.path.join(args.labels, clip, n + ".txt"), w, h) for n in names}
        preds, ms = predict_folder(model, os.path.join(args.frames, clip), sizes, cfg["full_long_side"], names=set(names))
        with open(os.path.join(args.out, f"predictions_{clip}.json"), "w") as fh:
            json.dump({"sizes": sizes, "frames": preds}, fh)
        tracks = json.load(open(os.path.join(args.labels, f"tracks_{clip}.json")))
        data[clip] = (labels, preds, tracks, ms)
        print(f"{clip}: {len(names)} frames, {ms:.0f} ms per frame")

    def score(hfov):
        per_clip, dets, gts, frames = {}, [], [], 0
        for clip, (labels, preds, tracks, ms) in data.items():
            d, g = score_clip(labels, preds, CLIPS[clip]["full_long_side"], hfov, tracks, CLIPS[clip]["fps"])
            for x in g:
                x["track"] = f"{clip}:{x['track']}"
            per_clip[clip] = {"what": CLIPS[clip]["what"], "frames": len(labels), "ms_per_frame": round(ms, 1),
                              "ap50": average_precision(d, len(g)), "bands": band_table(d, g, conf, len(labels))}
            dets, gts, frames = dets + d, gts + g, frames + len(labels)
        return {"hfov_deg": hfov, "map50_both_bands": average_precision(dets, len(gts)),
                "bands": band_table(dets, gts, conf, frames), "clips": per_clip}

    main_result = score(HFOV_DEG)
    result = {"weights": args.weights, "sizes": sizes, "conf": conf, **main_result,
              "other_fov": [score(f) for f in OTHER_FOV]}
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(result, fh, indent=1)

    md = [f"Detector run at long side {sizes}, score threshold {conf}, field of view {HFOV_DEG:.0f}°.", ""]
    md += table_md(result["bands"], "Both clips together")
    md += [f"mAP@0.5 over both bands: **{result['map50_both_bands']:.3f}**", ""]
    for clip, r in result["clips"].items():
        md += table_md(r["bands"], f"{clip} — {r['what']}")
    md += ["**If the field of view were different** (same detections, only the band of each box changes)", "",
           "| FOV | vehicles 0-200 / 200-400 m | detection rate | precision | false alarms / min |", "|---|---|---|---|---|"]
    for r in [main_result] + result["other_fov"]:
        a, b = r["bands"]["0-200 m"], r["bands"]["200-400 m"]
        md.append(f"| {r['hfov_deg']:.0f}° | {a['vehicles']} / {b['vehicles']} | {fmt(a['detection_rate'])} / {fmt(b['detection_rate'])} | "
                  f"{fmt(a['precision'])} / {fmt(b['precision'])} | {fmt(a['false_alarms_per_min'], 1)} / {fmt(b['false_alarms_per_min'], 1)} |")
    with open(os.path.join(args.out, "metrics.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
