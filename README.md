# Aerial Vehicle Detection with a Sub-500k-Parameter Detector

**Abstract.** A single-class vehicle detector with 363,742 parameters was trained on 185 frames from four drone clips, labelled by OWLv2 and verified manually. All model decisions were fixed on training data before a single evaluation run. On the evaluation clip of the brief (vehicles at ≈30 m) the detection rate is 0.74 at a precision of 0.67; on a second clip, added to cover 200–400 m, it is 0.09 below 200 m and 0.01 above. The detector does not transfer to a scene with unseen illumination.

**Repository.** Code: `labeling/`, `detector/`. Labels: `data/labels_*`. Metrics, [annotated frames](results/frames) and videos ([evaluation clip](results/eval_demo.mp4), [far clip](results/eval_far_demo.mp4)): `results/`. Model: `weights/`. Side experiments and logs: [`docs/experiments.md`](docs/experiments.md), cited as *Suppl.*

```
pip install -r requirements.txt && sh scripts/download_videos.sh   # Python 3.13
python labeling/prelabel.py --videos data/videos --frames-out data/frames && python labeling/crop_far.py
python detector/make_dataset.py && python detector/train.py   # optional
python detector/operating_point.py && python detector/gt_tracks.py && python detector/evaluate.py
```

## 1. Data

**Clips.** The five clips of the brief were available and are used in their assigned roles. The evaluation clip has no vehicles at 200–400 m (median vehicle length 377 px of 3840, ≈30 m by Section 4), so one clip was added under rule 4: Pexels 5356780, an urban interchange, chosen from 19 candidates for its nadir viewpoint, which matches the evaluation clip. No nadir clip at ≈300 m was found; this one lies at the near edge of the band.

*Table 1. Clips and sampled frames; vehicle length is the median longer box side.*

| Role | Pexels ID | Frames | Sampling | Vehicle length | Distance |
|---|---|---|---|---|---|
| train A | 8968356 | 39 | 2 fps | 15 px of 1920 | ≈390 m |
| train B | 5382494 | 63 | 2 fps | 36 px of 3840 | ≈325 m |
| train C | 8457857 | 34 | 2 fps | 72 px of 3840 | ≈160 m |
| train D | 3405804 | 49 | 2 fps | 125 px of 3840 | ≈95 m |
| eval | 32179597 | 306 | 10 fps | 377 px of 3840 | ≈30 m |
| eval-far | 5356780 | 38 | 2.5 fps, 15 s, window | 66 px of 4096 | ≈190 m |

**Frame sampling.** Training clips were sampled at 2 fps: consecutive frames are nearly identical, so a higher rate adds annotation cost only. The evaluation clip was sampled at 10 fps, since time to first detection needs fine temporal resolution and a frame holds only 2–4 vehicles. A full far-clip frame holds ≈130 vehicles, too many to verify; only the central 1920×1080 window of every tenth frame is used, fixed before any detector existed.

## 2. Labels

**Pre-labelling.** Three detectors were compared on 15 training frames (Suppl. §1). YOLO11x (COCO) misses small vehicles in nadir views: 20 boxes on the clip A frames against 161 for OWLv2. OWLv2 base gave the most valid vehicles and the tightest boxes and is the only source of draft boxes (score ≥ 0.20; full frame plus overlapping tiles). Grounding DINO tiny and YOLO11x only mark each OWLv2 box as *confirmed* (IoU ≥ 0.5) or *unconfirmed*. None of the three lists an aerial dataset in its training data; Grounding DINO base does and was excluded (rule 3). Drafts were filtered automatically before import, with thresholds set on training clips only (Suppl. §2).

**Class definition.** `vehicle` covers cars, vans, pickups, trucks (tractor and trailer as one box) and buses, moving or parked. Motorcycles, bicycles and pedestrians are excluded, since the range estimate assumes a 4.5 m vehicle; a detection on one counts as a false alarm. Boxes exclude the shadow. Vehicles less than about half visible are labelled `ignore`: not scored, masked in training. The rules were written before verification (`labeling/GUIDELINES.md`).

**Manual verification** was carried out in Label Studio on the imported drafts. *Evaluation clips:* every box in every frame was inspected and missed vehicles were added; an automatic consistency check then led to 20 further corrections, made by the AI assistant and subsequently reviewed and accepted by the annotator. Labels were frozen before the detector was applied. *Training clips:* every box in every frame was inspected, confirmed and unconfirmed alike. In total, on 529 frames, of 7,664 draft boxes about 1,290 were removed and 270 fixed (moved or resized), and about 160 missed vehicles were added: 1,005 / 180 / 141 on the training clips and 288 / 86 / 21 on the two evaluation clips, leaving 4,443 and 1,959 vehicle boxes (per clip: Suppl. §3).

**Residual label noise.** Of the confirmed training boxes 16 % were changed: agreement between two models does not make a box correct. On three random frames per clip, marked beforehand as audit frames, the rate was 23 %; read as an upper bound, up to ≈7 % of the confirmed boxes elsewhere (≈280) may still be wrong (Suppl. §3).

## 3. Training

**Architecture.** YOLO11 (Ultralytics 8.4.225), defined in [`detector/yolo11-p34.yaml`](detector/yolo11-p34.yaml). Changes relative to YOLO11n (2.59 M parameters for one class): (i) the stride-32 stage, which holds over half of the parameters and serves only large objects, is removed, leaving heads at strides 8 and 16; (ii) width multiplier 0.1875 instead of 0.25; (iii) `reg_max` 8 instead of 16; (iv) no C2PSA block. The result has **363,742 parameters** and 2.5 GFLOPs at 640×640 (rejected alternative: Suppl. §4).

**Training set.** Frames were cut into 640×640 tiles at scales a factor of 2 apart, so that vehicles are 9–150 px long: 6,047 tiles with 21,456 boxes. Boxes less than 60 % inside a tile and `ignore` regions are masked. Validation is the last 20 % of each clip's frames (38 frames, 1,571 tiles): one contiguous block, since a random split would put near-duplicate frames on both sides.

**Optimisation.** Random initialisation, 150 epochs, batch size 64, mosaic, flips in both directions, colour jitter; 111 min on one Kaggle T4. The best validation epoch (130) was kept: mAP50 0.853, mAP50-95 0.605.

## 4. Evaluation setup

**Decisions fixed before evaluation (rule 1).** Input resolution and score threshold were selected on training data (`detector/operating_point.py`): long sides of 1280, 1920, 2560 and 1280 + 2560 px were compared on the 38 validation frames and on 10 close-range crops of clip D, added because evaluation vehicles had been seen during annotation to be larger than any training vehicle. The pre-specified rule yielded **2560 px and a threshold of 0.43** (Suppl. §6). The evaluation clips were then processed once; a 4K frame takes 246 ms on an Apple M4 CPU (PyTorch, no export or quantisation).

**Distance.** The distance to a vehicle is estimated as *d = f L / l*, with the focal length *f = W / (2 tan(θ/2))*, where *L* = 4.5 m is the reference vehicle length, *l* the longer box side and *W* the longer frame side in pixels, and *θ* = 73° the assumed horizontal field of view. Trucks and buses are thereby placed closer than they are, vehicles cut by the frame border further. *θ* is unknown, and the far clip straddles the band boundary: 36 % of its vehicles lie beyond 200 m at 73°, 62 % at 66° and 20 % at 78° (all three: `results/metrics.md`).

**Metrics.** Detections are matched per frame, by decreasing score, to the free ground-truth box of highest IoU; IoU ≥ 0.5 is a true positive, anything else a false positive unless half of it lies on an `ignore` region. True positives and misses take the band of the ground-truth box, false positives the band implied by their own size. *False alarms per minute* follows the brief's formula, FP × 60 / N_frames, i.e. per 60 evaluated frames; the rate per minute of video (FP × 60 / duration) is given in parentheses. *Time to first detection* is the interval from the first labelled frame of a vehicle to its first detection, averaged over the vehicles detected at all; ground-truth boxes were linked into tracks by optical flow (`detector/gt_tracks.py`).

## 5. Results

*Table 2. Metrics per distance band over both evaluation clips, and for 0–200 m per clip. In parentheses: false alarms per minute of video; vehicles detected at least once. mAP@0.5 over both bands: **0.31**.*

| Metric | 0–200 m | 200–400 m | 0–200 m, eval clip | 0–200 m, far clip |
|---|---|---|---|---|
| Ground-truth boxes | 1530 | 417 | 795 | 735 |
| Detection rate | 0.43 | 0.01 | 0.74 | 0.09 |
| Precision | 0.70 | 0.08 | 0.67 | 1.00 |
| False alarms / min | 49.9 (375) | 10.6 (80) | 56.1 (561) | 0.0 (0) |
| Time to first detection, mean | 0.99 s (34 of 108) | 2.00 s (2 of 92) | 0.54 s (10 of 11) | 1.18 s (24 of 97) |
| AP@0.5 | 0.45 | 0.02 | 0.65 | 0.35 |

**Close range.** In the evaluation clip the detector finds 74 % of the vehicles but produces 570 false positives in 306 frames: 114 duplicate or partial boxes on labelled vehicles, the remainder small boxes on road furniture. Of the 570, 284 are too small to fall into the 0–200 m band; precision over all detections in this clip is 0.51. At the selected resolution an evaluation vehicle is ≈250 px long, beyond the 9–150 px range of the training tiles; the close-range crops did not reveal this.

**Far range.** Object size does not explain the failure: far-clip vehicles are ≈41 px long at inference, and validation frames with vehicles of 20–80 px reach AP 0.875. Even without a score threshold only 33 % of the far-clip vehicles are matched by a detection, against 84 % in the evaluation clip. Those detected are mostly bright vehicles oriented along the vertical image axis (Suppl. §8). The clip was recorded under low sun: every vehicle casts a hard shadow, which no training clip shows. We hypothesise that the detector has overfitted to the four training scenes; this was not tested. Validation frames come from the training clips, so the validation mAP50 of 0.85 said nothing about an unseen scene. Under rule 1 nothing was retrained or re-thresholded after these numbers were seen.

## 6. What next

1. **Scene-level validation:** leave-one-clip-out cross-validation for every model decision.
2. **Scene diversity:** more clips rather than more frames (low sun, hard shadows, altitudes of 250–350 m), plus appearance augmentation (brightness, synthetic shadows, rotations).
3. **Altitude-dependent input resolution**, since one fixed resolution oversizes close vehicles; suppression of nested boxes; temporal filtering over 2–3 frames against false alarms.

**Use of AI.** Claude Code wrote most of the code and drafted this report; the plan and the annotation guidelines were developed in dialogue with it. Manual verification in Label Studio was performed by the author.
