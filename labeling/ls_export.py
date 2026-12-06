"""Export the hand-checked labels from Label Studio and count what the check changed
against the draft boxes (kept / fixed / removed / added / ignore).

Usage: python labeling/ls_export.py --out data/labels_final [--token-file data/.ls_token]
"""
import argparse
import glob
import json
import os
import urllib.request
from collections import Counter, defaultdict

DRAFT_VERSION = "draft-v1"
FINAL = {"vehicle": 0, "check_owl": 0, "check_dino": 0, "ignore": 1}
SAME_IOU = 0.98
SAME_BOX = 0.9   # two final boxes overlapping this much are one box saved twice


def draft_ids(task):
    return {r["id"] for p in task.get("predictions", []) if p.get("model_version") == DRAFT_VERSION for r in p["result"]}


def get(url, token, path):
    req = urllib.request.Request(url.rstrip("/") + path, headers={"Authorization": f"Token {token}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


NO_LABEL = []  # boxes saved without a label: reported, not exported


def boxes_of(result, where=""):
    """Label Studio regions -> {region id: (label, x1, y1, x2, y2)} in 0..1 of the image."""
    out = {}
    for r in result:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        if not v.get("rectanglelabels"):
            NO_LABEL.append(where)
            continue
        x1, y1 = max(0.0, v["x"] / 100), max(0.0, v["y"] / 100)
        x2, y2 = min(1.0, (v["x"] + v["width"]) / 100), min(1.0, (v["y"] + v["height"]) / 100)
        if x2 > x1 and y2 > y1:
            out[r["id"]] = (v["rectanglelabels"][0], x1, y1, x2, y2)
    return out


def iou(a, b):
    iw, ih = min(a[3], b[3]) - max(a[1], b[1]), min(a[4], b[4]) - max(a[2], b[2])
    i = max(0.0, iw) * max(0.0, ih)
    u = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - i
    return i / u if u > 0 else 0.0


def compare(draft, final):
    """Counter of (draft label or 'none', outcome)."""
    c = Counter()
    for rid, d in draft.items():
        f = final.get(rid)
        if f is None:
            c[d[0], "removed"] += 1
        elif FINAL[f[0]] == 1:
            c[d[0], "ignore"] += 1
        elif iou(d, f) < SAME_IOU:
            c[d[0], "fixed"] += 1
        else:
            c[d[0], "kept"] += 1
    for rid, f in final.items():
        if rid not in draft:
            c["none", "ignore" if FINAL[f[0]] == 1 else "added"] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--token-file", default="data/.ls_token")
    ap.add_argument("--out", default="data/labels_final")
    args = ap.parse_args()
    token = open(args.token_file).read().strip()

    per_clip = defaultdict(Counter)   # clip -> (draft label, outcome) -> n
    audit = defaultdict(Counter)      # clip -> same, audit frames only
    frames = defaultdict(lambda: Counter())
    written = defaultdict(list)

    for proj in get(args.url, token, "/api/projects/?page_size=100")["results"]:
        page = 1
        while True:
            res = get(args.url, token, f"/api/tasks/?project={proj['id']}&fields=all&page_size=200&page={page}")
            tasks = res["tasks"] if isinstance(res, dict) else res
            for t in tasks:
                clip, name = t["data"]["clip"], f"{t['data']['clip']}_{t['data']['frame']:05d}"
                frames[clip]["total"] += 1
                anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
                if not anns:
                    continue
                final = boxes_of(max(anns, key=lambda a: a["updated_at"])["result"], f"{name} (task {t['id']})")
                # Two boxes on exactly the same spot cannot be told apart on screen, so the annotator
                # cannot remove one. (merge.py produced such pairs on the far clip.) Keep one of each.
                for rid in list(final):
                    if any(o != rid and o in final and FINAL[final[o][0]] == FINAL[final[rid][0]]
                           and iou(final[o], final[rid]) >= SAME_BOX and (o in draft_ids(t)) >= (rid in draft_ids(t))
                           and (o < rid or (o in draft_ids(t)) > (rid in draft_ids(t))) for o in list(final)):
                        del final[rid]
                        frames[clip]["twins_removed"] += 1
                draft = {}
                for p in t.get("predictions", []):
                    if p.get("model_version") == DRAFT_VERSION:
                        draft = boxes_of(p["result"])
                diff = compare(draft, final)
                per_clip[clip].update(diff)
                frames[clip]["checked"] += 1
                if t["data"].get("audit") and proj["title"] == "vehicles-train":
                    audit[clip].update(diff)
                    frames[clip]["audit"] += 1
                written[clip].append((name, sorted((FINAL[b[0]], *b[1:]) for b in final.values())))
            if len(tasks) < 200:
                break
            page += 1

    for clip, items in written.items():
        d = os.path.join(args.out, clip)
        os.makedirs(d, exist_ok=True)
        for old in glob.glob(os.path.join(d, "*.txt")):
            os.remove(old)
        for name, boxes in items:
            with open(os.path.join(d, name + ".txt"), "w") as fh:
                for cls, x1, y1, x2, y2 in boxes:
                    fh.write(f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "classes.txt"), "w") as fh:
        fh.write("vehicle\nignore\n")

    def total(c, outcome, labels=None):
        return sum(n for (lab, out), n in c.items() if out == outcome and (labels is None or lab in labels))

    report = {}
    print(f"{'clip':13s} {'frames':>9s} {'draft':>6s} {'kept':>6s} {'fixed':>6s} {'removed':>8s} {'added':>6s} {'ignore':>7s} {'final':>6s}")
    for clip in sorted(frames):
        c = per_clip[clip]
        row = {k: total(c, k) for k in ("kept", "fixed", "removed", "added", "ignore")}
        row["draft"] = sum(n for (lab, _), n in c.items() if lab != "none")
        row["final_vehicles"] = row["kept"] + row["fixed"] + row["added"]
        row["frames_checked"], row["frames_total"] = frames[clip]["checked"], frames[clip]["total"]
        row["twin_boxes_removed"] = frames[clip]["twins_removed"]
        row["detail"] = {f"{lab}->{out}": n for (lab, out), n in sorted(c.items())}
        if frames[clip]["audit"]:
            a = audit[clip]
            green = sum(n for (lab, _), n in a.items() if lab == "vehicle")
            wrong = sum(n for (lab, out), n in a.items() if lab == "vehicle" and out != "kept")
            final_v = total(a, "kept") + total(a, "fixed") + total(a, "added")
            row["audit"] = {"frames": frames[clip]["audit"], "green_boxes": green, "green_changed": wrong,
                            "green_removed": total(a, "removed", {"vehicle"}), "green_fixed": total(a, "fixed", {"vehicle"}),
                            "vehicles_final": final_v, "vehicles_added": total(a, "added")}
            rest_green = sum(n for (lab, _), n in c.items() if lab == "vehicle") - green
            rest_wrong = sum(n for (lab, out), n in c.items() if lab == "vehicle" and out != "kept") - wrong
            row["other_frames"] = {"green_boxes": rest_green, "green_changed": rest_wrong}
        report[clip] = row
        print(f"{clip:13s} {row['frames_checked']:4d}/{row['frames_total']:<4d} {row['draft']:6d} {row['kept']:6d} {row['fixed']:6d} "
              f"{row['removed']:8d} {row['added']:6d} {row['ignore']:7d} {row['final_vehicles']:6d}")
    for clip, row in report.items():
        if "audit" in row:
            a = row["audit"]
            o = row["other_frames"]
            print(f"audit {clip}: {a['frames']} frames, green boxes changed {a['green_changed']}/{a['green_boxes']} "
                  f"(removed {a['green_removed']}, moved {a['green_fixed']}), vehicles the draft missed "
                  f"{a['vehicles_added']}/{a['vehicles_final']} | other frames: green boxes changed {o['green_changed']}/{o['green_boxes']}")
    if NO_LABEL:
        print("WARNING, boxes without a label were left out:", ", ".join(NO_LABEL))
    with open(os.path.join(args.out, "changes.json"), "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
