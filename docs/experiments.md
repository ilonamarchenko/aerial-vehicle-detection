# Side experiments, counts and logs

Everything the README refers to but has no room for. Numbers come from the files named in each section.

## 1. Which model labels the frames

15 frames of the training clips (3–4 per clip), three candidates, boxes clustered at IoU ≥ 0.5
(`scripts/labeler_bakeoff/`). Number of boxes per clip and how many models agree on a box:

| clip | YOLO11x (COCO) | Grounding DINO tiny | OWLv2 base | all three | DINO + OWLv2 only | OWLv2 only | median box, px |
|---|---|---|---|---|---|---|---|
| train A | 20 | 128 | 161 | 19 | 88 | 54 | 15 |
| train B | 31 | 87 | 78 | 27 | 26 | 24 | 46 |
| train C | 113 | 123 | 159 | 99 | 16 | 34 | 82 |
| train D | 91 | 156 | 241 | 68 | 52 | 110 | 88 |

Thresholds: YOLO11x 0.25, Grounding DINO 0.30, OWLv2 0.20. On the overlays YOLO11x finds the big
vehicles and almost none of the 15 px cars of clip A; OWLv2 finds the most real vehicles and has the
tightest boxes; Grounding DINO adds billboards, roofs and shadows of its own. Hence: OWLv2 is the
source of the boxes, the other two only say which OWLv2 boxes a second model agrees with.

Not used: Grounding DINO base. Its training data includes ODinW-35, which contains aerial drone
sets, so it would break rule 3. Grounding DINO tiny (O365, GoldG, Cap4M) and OWLv2 base
(`google/owlv2-base-patch16-ensemble`) have no aerial dataset in their model cards.

## 2. What the draft clean-up removed before the manual check

`labeling/merge.py`, counts from `data/labels_draft/summary.json`. "green" = OWLv2 box confirmed by a
second model, "red" = OWLv2 only.

| clip | frames | green | red | part of a vehicle | group box | oversize | too small (D) | low score (D) | DINO-only, not shown | shadow box swapped |
|---|---|---|---|---|---|---|---|---|---|---|
| train A | 39 | 1367 | 471 | 29 | 0 | 1 | – | – | 340 | – |
| train B | 63 | 724 | 313 | 25 | 9 | 0 | – | – | 591 | – |
| train C | 34 | 1027 | 64 | 195 | 18 | 0 | – | – | 78 | – |
| train D | 49 | 1211 | 152 | 85 | 6 | 1 | 1166 | 300 | 651 | – |
| eval | 306 | 238 | 668 | 31 | 0 | 0 | – | – | 0 | – |
| far clip, full frame | 75 | 5762 | 4138 | 487 | 15 | 68 | – | – | 694 | 862 |

The rules and their thresholds were set by eye on contact sheets of 60 random boxes per training clip
and box type. Boxes only Grounding DINO found: about 1 in 10 was a vehicle, so they are not shown to
the annotator; missed vehicles are added by hand instead. Clip D is full of motorcycles: boxes under
0.45× the frame's median confirmed box area and OWLv2-only boxes scoring under 0.30 are dropped there.
The far clip has one rule of its own (a car + shadow box is swapped for OWLv2's lower-scoring box of the
car alone, 862 times); it is an eval clip, so every box was checked by hand anyway.

The far clip is then cut to the centre 1920×1080 window of every second exported frame
(`labeling/crop_far.py`): 38 frames, 1429 draft boxes, 53 of them cut by the window edge and marked ignore.

## 3. What the manual check changed

`labeling/ls_export.py` → `data/labels_final/changes.json`. A box is "moved" if its IoU with the draft
box is below 0.98.

| clip | frames | draft boxes | kept | moved | removed | added | ignore | final vehicles |
|---|---|---|---|---|---|---|---|---|
| eval | 306 | 906 | 760 | 20 | 108 | 15 | 18 | 795 |
| far clip window | 38 | 1429 | 1092 | 66 | 180 | 6 | 95 | 1164 |
| train A | 39 | 1838 | 1449 | 20 | 367 | 83 | 3 | 1552 |
| train B | 63 | 1037 | 767 | 38 | 215 | 19 | 17 | 824 |
| train C | 34 | 1091 | 741 | 108 | 241 | 10 | 1 | 859 |
| train D | 49 | 1363 | 1165 | 14 | 182 | 29 | 2 | 1208 |

Of the 180 boxes removed on the far clip, 16 were exact copies of another box produced by the shadow
rule of `merge.py` (a bug, fixed in the script afterwards); the export removes them automatically.

How good are the green training boxes? The plan asked for every red box on every frame and for every
green box on three random frames per clip (the audit frames). In practice the annotator looked at green
and red boxes on all frames. Counts for the audit frames and for the others:

| clip | green boxes on the 3 frames | changed | of these removed / moved | vehicles the draft missed | green boxes changed on the other frames |
|---|---|---|---|---|---|
| train A | 94 | 14 | 13 / 1 | 3 of 101 | 161 of 1273 |
| train B | 53 | 16 | 5 / 3 | 2 of 46 | 75 of 671 |
| train C | 108 | 34 | 22 / 12 | 1 of 89 | 261 of 919 |
| train D | 91 | 17 | 14 / 3 | 2 of 93 | 132 of 1120 |
| all | 346 | 81 (23 %) | 54 / 19 | 8 of 329 (2.4 %) | 629 of 3983 (16 %) |

So boxes two models agree on are still wrong often: 710 of 4,329 green boxes were changed (16 %), in
clips C and D mostly parts of trucks and motorcycles. On the audit frames the share is 23 %, on the other
frames 16 %. If the audit frames got the more careful look, the gap says that up to about 7 % of the green
boxes on the other frames, about 280 boxes, may still carry an error. This is an upper bound from 12
frames, not a measurement.

An automatic pass over the final training labels (box inside a box, IoU ≥ 0.5 between two boxes)
flags about 60 pairs. Most are legitimate (a car next to a truck in an oblique view); about 25 in clips C and D
are real errors: a box on a truck cab inside the truck's box, one box around two vehicles. They were
found after the manual check and left in the training labels.

Fixes made on the eval clips from the same kind of automatic pass, before the detector was run on them:
20 boxes on 15 frames: 16 removed (10 second boxes or boxes on a part of a
vehicle, 4 motorcycles, 2 non-vehicles), 2 accidentally deleted boxes restored, 1 box resized, 1 box that had
been saved without a label labelled. They were applied by the AI assistant from crops of the flagged boxes. The annotator looked through all 20
afterwards (after the evaluation run) and accepted them; none was changed.

## 4. Which cut-down YOLO11

Trial run on the *unchecked* draft labels, only to choose the layout (training clips only, 100 epochs,
validation = last 20 % of each clip's frames; logs in `docs/logs/trial_draft_labels_*.csv`):

| model | what is cut | parameters | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| `yolo11-p34` | no stride-32 stage, width 0.1875, reg_max 8, no C2PSA | 363,742 | 0.854 | 0.720 | 0.798 | 0.547 |
| `yolo11-p345` | all three scales kept, width 0.125, max 512 channels, reg_max 8 | 378,891 | 0.830 | 0.707 | 0.777 | 0.518 |

`yolo11-p34` was taken. Both numbers are measured against draft labels, so only their order means anything.

## 5. Final training

`detector/train.py` on Kaggle (one T4, 111 minutes), log in `docs/logs/train_final_yolo11-p34.csv`,
settings in `docs/logs/train_final_args.yaml`. 6,047 training tiles with 21,456 boxes (1,735 tiles without
a vehicle), 1,571 validation tiles with 6,599 boxes.

| epoch | mAP50 | mAP50-95 |
|---|---|---|
| 10 | 0.722 | 0.432 |
| 25 | 0.806 | 0.527 |
| 50 | 0.834 | 0.569 |
| 75 | 0.851 | 0.593 |
| 100 | 0.850 | 0.596 |
| 130 (kept) | 0.853 | 0.605 |
| 150 | 0.851 | 0.601 |

## 6. Frame size and score threshold

`detector/operating_point.py` → `results/operating_point.json`. 38 validation frames of the training
clips as whole frames, plus 10 close-range crops (centre 1280×720 of the clip D validation frames).

| long side | AP, validation frames | AP, close-range crops | mean | best F1 | at score |
|---|---|---|---|---|---|
| 1280 | 0.788 | 0.874 | 0.831 | 0.815 | 0.36 |
| 1920 | 0.858 | 0.868 | 0.863 | 0.856 | 0.35 |
| **2560** | 0.875 | 0.915 | **0.895** | 0.874 | **0.43** |
| 1280 + 2560 | 0.870 | 0.911 | 0.891 | 0.858 | 0.46 |

Within 0.01 of the best mean: 2560 and 1280 + 2560; the cheaper one, 2560, is taken.
In hindsight the close-range crops were a poor stand-in: they are clip D pixels enlarged twice, and they
said 2560 is fine for big cars, while on the real eval clip a 2560 frame shows 250 px cars and the
detector puts second boxes on them (section 8).

## 7. Eval numbers in full

`results/metrics.md` and `results/metrics.json`: both clips together, each clip alone, the split by
band under a field of view of 66° and 78°, median and maximum time to first detection.

## 8. What goes wrong, counted on the eval clips after the run

Nothing below fed back into the model.

Eval clip, 570 false alarms in 306 frames (1.9 per frame) at the chosen threshold:
114 lie mostly on a labelled vehicle (a second or partial box on the same car), 456 elsewhere.
The ones elsewhere are small: median 35 px long in the full frame (a car is 377 px); 227 of all false
alarms are smaller than a car at 400 m would be.

Far clip, 72 of 1164 vehicles found:

| vehicles | boxes | found |
|---|---|---|
| driving up/down the image (box taller than wide) | 530 | 12 % |
| driving left/right (box wider than tall) | 634 | 1 % |
| darkest third (mean grey 45 inside the box) | 388 | 3 % |
| middle third (96) | 388 | 2 % |
| brightest third (181) | 388 | 14 % |
| brightest third, up/down | 223 | 22 % |
| brightest third, left/right | 165 | 3 % |

At score ≥ 0.01, with no threshold at all, 33 % of the far-clip vehicles have a matching box, against
84 % on the eval clip: the detector mostly does not respond to these cars, it is not a threshold problem.

## 9. How the scripts work

Details that the README has no room for, one paragraph per script.

`labeling/prelabel.py`. Every model sees the whole frame (large vehicles) plus overlapping 1024 px tiles
(small vehicles). Raw detections are stored with low score floors; thresholds are applied later, in `merge.py`.

`labeling/ls_import.py`. Three Label Studio projects: training clips, eval clip, far clip. Draft boxes are
imported as predictions, the draft files stay untouched. Training frames come in two passes (every other
frame of each clip, then the rest), so stopping early would still leave an even sample of every clip.
Label Studio has to run with `LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true` and
`LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<repo>/data`.

`labeling/crop_far.py`. A box cut by the window edge keeps its label if at least half of it is inside,
becomes `ignore` below that, and is dropped below 15 %. Pixels are not resized, so the distance estimate
keeps using the full frame width of 4096 px.

`labeling/ls_export.py`. When two final boxes of one class sit on the same spot (IoU ≥ 0.9), one of them is
dropped and counted as removed.

`detector/make_dataset.py`. Every frame is resized to a ladder of scales (factor 2, never enlarged more than
1.5×) and each copy is cut into tiles. A box with at least 60 % of its area inside a tile is kept and clipped
to the tile. Otherwise, and for `ignore` boxes and boxes under 6 px, the pixels are painted grey, so the
model is taught neither "vehicle" nor "background" there. One in five tiles without a vehicle is kept as a
negative example.

`detector/predict.py`. The frame is resized so that its long side equals each value of the operating point,
the model runs on each copy, and the boxes are merged by one NMS (IoU 0.6). The far-clip window is scaled by
the factor the full 4096 px frame would get, so the detector sees the pixels it would see inside the full frame.

`detector/operating_point.py`. The rule was written down before the final weights existed: rank the
candidates by the mean of the two APs (validation frames, close-range crops); among those within 0.01 of
the best take the cheapest; then take the score threshold with the highest F1 over both sets together.
Sizes above 2560 px were not tried: the cost of a pass grows with the square of the size.

`detector/gt_tracks.py`. The labelled frames are 0.1 s (eval clip) and 0.4 s (far clip) apart; in 0.4 s a car
on a highway moves further than its own length, so boxes cannot be linked by overlap. Every box is carried
through the video frames in between by Lucas-Kanade optical flow on corner points inside it; its shift is
the median over the points that moved differently from the background (fewer than three such points: the
vehicle is taken to stand still). The shifted box is matched to the boxes of the next labelled frame: best
total IoU (at least 0.1), then the nearest free box within 0.75 of a vehicle length. A box nobody claims
starts a new track. Result: 12 tracks in the eval clip, 213 in the far-clip window.

`detector/metrics.py`. The longer box side stands for the vehicle length. This also holds for a car at 45°
to the image axes: 0.71 × (4.5 + 1.8) = 4.45 m.
