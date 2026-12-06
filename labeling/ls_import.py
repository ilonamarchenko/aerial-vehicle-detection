"""Load frames and draft boxes into Label Studio as pre-annotations for the manual check.
Training and eval clips go into separate projects.

Usage: python labeling/ls_import.py --draft data/labels_draft --frames data/frames --token-file data/.ls_token [--only vehicles-eval]
"""
import argparse
import glob
import json
import os
import random
import urllib.request

PROJECTS = {
    "vehicles-train": ["train_A", "train_B", "train_C", "train_D"],
    "vehicles-eval": ["eval"],
    "vehicles-eval-far": ["eval_far_roi"],
}
CLASSES = ["vehicle", "check_owl", "check_dino", "ignore"]  # class ids of the draft files
MODEL_VERSION = "draft-v1"
AUDIT_PER_CLIP = 3
NOTE_QUICK = "QUICK: check the red boxes"
NOTE_FULL = "FULL: check every box, add missed vehicles"
CONFIG = """<View>
  <Header value="$clip  frame $frame  |  $note"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2" opacity="0.15">
    <Label value="vehicle" background="#2ecc71" hotkey="1"/>
    <Label value="check_owl" background="#e74c3c" hotkey="2"/>
    <Label value="ignore" background="#7f8c8d" hotkey="4"/>
  </RectangleLabels>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
</View>"""


class LS:
    def __init__(self, url, token):
        self.url, self.token = url.rstrip("/"), token

    def call(self, method, path, body=None):
        req = urllib.request.Request(self.url + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": f"Token {self.token}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read()
        return json.loads(raw) if raw else None


def tasks_for(clip, draft_dir, frames_dir, doc_root, size, audit=None):
    """audit=None: every frame gets the full check. Otherwise the number of audit frames."""
    W, H = size
    out = []
    txts = sorted(glob.glob(os.path.join(draft_dir, clip, "*.txt")))
    full = set(txts) if audit is None else set(random.Random(clip).sample(txts[0::2], audit))
    for txt in txts:
        frame = os.path.basename(txt)[:-4]
        jpg = os.path.join(frames_dir, clip, frame + ".jpg")
        assert os.path.exists(jpg), jpg
        rel = os.path.relpath(os.path.abspath(jpg), os.path.abspath(doc_root))
        result = []
        for k, line in enumerate(open(txt)):
            c, cx, cy, w, h, score = line.split()
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)
            result.append({
                "id": f"{frame}_{k}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                "original_width": W, "original_height": H, "image_rotation": 0, "score": float(score),
                "value": {"x": (cx - w / 2) * 100, "y": (cy - h / 2) * 100, "width": w * 100, "height": h * 100,
                          "rotation": 0, "rectanglelabels": [CLASSES[int(c)]]},
            })
        out.append({
            "data": {"image": f"/data/local-files/?d={rel}", "clip": clip, "frame": int(frame.split("_")[-1]),
                     "audit": txt in full, "note": NOTE_FULL if txt in full else NOTE_QUICK},
            "predictions": [{"model_version": MODEL_VERSION, "result": result}],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default="data/labels_draft")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--doc-root", default="data")
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--token-file", default="data/.ls_token")
    ap.add_argument("--only", nargs="*", default=None, help="project titles to import (default: all)")
    args = ap.parse_args()

    ls = LS(args.url, open(args.token_file).read().strip())
    sizes = {c: s["image_size"] for c, s in json.load(open(os.path.join(args.draft, "summary.json")))["clips"].items()}
    existing = {p["title"] for p in ls.call("GET", "/api/projects/?page_size=100")["results"]}

    for title, clips in PROJECTS.items():
        if args.only and title not in args.only:
            continue
        if title in existing:
            print(title, "already exists, skipped")
            continue
        train = title == "vehicles-train"
        per_clip = [tasks_for(c, args.draft, args.frames, args.doc_root, sizes[c], AUDIT_PER_CLIP if train else None)
                    for c in clips if c in sizes]
        if train:  # two passes: every other frame of each clip, then the rest
            tasks = [t for pc in per_clip for t in pc[0::2]] + [t for pc in per_clip for t in pc[1::2]]
        else:
            tasks = [t for pc in per_clip for t in pc]
        if not tasks:
            print(title, "no draft labels, skipped")
            continue
        p = ls.call("POST", "/api/projects/", {"title": title, "label_config": CONFIG,
                                                "sampling": "Sequential sampling", "show_collab_predictions": True})
        ls.call("POST", "/api/storages/localfiles", {"project": p["id"], "title": "frames",
                                                     "path": os.path.abspath(args.frames), "use_blob_urls": False})
        for k in range(0, len(tasks), 50):
            ls.call("POST", f"/api/projects/{p['id']}/import", tasks[k:k + 50])
        ls.call("PATCH", f"/api/projects/{p['id']}/", {"model_version": MODEL_VERSION})
        boxes = sum(len(t["predictions"][0]["result"]) for t in tasks)
        print(f"{title}: {len(tasks)} frames ({sum(t['data']['audit'] for t in tasks)} full check), {boxes} draft boxes"
              f" -> {args.url}/projects/{p['id']}")


if __name__ == "__main__":
    main()
