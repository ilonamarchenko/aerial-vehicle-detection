"""Take a few frames from the training clips for the labeller comparison (the eval clip is not touched).

Usage: python scripts/labeler_bakeoff/extract_frames.py data/videos data/bakeoff/frames
"""
import os
import sys

import cv2

# clip -> positions in the clip (fraction of its length)
PICKS = {
    "train_A": [0.10, 0.50, 0.90],
    "train_B": [0.05, 0.35, 0.65, 0.95],
    "train_C": [0.03, 0.20, 0.40, 0.60],  # the last third is mostly sky
    "train_D": [0.03, 0.30, 0.60, 0.95],
}

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for clip, fracs in PICKS.items():
    d = os.path.join(root, clip)
    path = os.path.join(d, [f for f in os.listdir(d) if f.endswith(".mp4")][0])
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frac in fracs:
        idx = int(n * frac)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, im = cap.read()
        assert ok, (clip, idx)
        name = f"{clip}_{idx:05d}.jpg"
        cv2.imwrite(os.path.join(out, name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(name, im.shape[1], "x", im.shape[0])
