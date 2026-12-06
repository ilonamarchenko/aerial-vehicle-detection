# Labelling rules

Written before the manual check started. Three things were added after it: the note that "half" is judged by eye, the note on what was checked in practice, and the last paragraph about the automatic pass. The same rules apply to training and eval clips.

## What is a vehicle

- Cars, vans, pickups, trucks, buses. One class, `vehicle`.
- A truck with a trailer is one box.
- Parked vehicles count the same as moving ones.
- Motorcycles, bicycles and people are **not** vehicles: no box.

## The box

- Tight around the vehicle body.
- The shadow is not part of the vehicle. If a draft box includes it, the box is pulled back to the body.

## Partly visible vehicles

- Roughly half of the vehicle or more visible (frame edge, tree, bridge): a normal box around the visible part.
- Clearly less than half visible: an `ignore` box. Ignore boxes are not scored (a detection there is neither a hit nor a false alarm) and are masked out of the training images.
- "Half" is judged by eye, so vehicles near the limit are labelled either way.

## Where the boxes come from

Draft boxes are OWLv2 detections (`labeling/prelabel.py`, `labeling/merge.py`). Grounding DINO and YOLO11x add no boxes, they only mark which OWLv2 boxes a second model agrees with:

- green `vehicle`: a second model found the same box,
- red `check_owl`: only OWLv2 found it.

After the check both colours mean `vehicle`.

## How much is checked by hand

| Clips | What is checked |
|---|---|
| eval, eval_far_roi | every box on every frame, missed vehicles added; frozen before the detector's predictions on them exist and not edited afterwards |
| train A–D | every red box on every frame; on 3 random frames per clip every green box too, and missed vehicles are added |

This table is the minimum the plan asked for. In practice the annotator looked at the green boxes on every training frame as well, not only on the three marked frames per clip. `labeling/ls_export.py` counts kept / fixed / removed / added boxes against the draft.

After the manual check of the eval clips an automatic pass over the final labels (box inside a box, very small boxes, boxes saved without a label) listed suspicious boxes; the 20 fixes made from that list are described in `docs/experiments.md`, section 3.
