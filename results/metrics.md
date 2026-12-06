Detector run at long side [2560], score threshold 0.431, field of view 73°.

**Both clips together**

| Metric | 0-200 m | 200-400 m |
|---|---|---|
| Ground-truth vehicles (boxes) | 1530 | 417 |
| Detection rate, TP / (TP + FN) | 0.43 | 0.01 |
| Precision, TP / (TP + FP) | 0.70 | 0.08 |
| False alarms / min, FP × 60 / N_frames | 49.9 | 10.6 |
| Time to first detection, mean (s) | 0.99 | 2.00 |
| Vehicles (tracks) / never detected | 108 / 74 | 92 / 90 |
| AP@0.5 | 0.448 | 0.016 |

N_frames = 344. Boxes that would be beyond 400 m by their size: 12 ground-truth vehicles, 227 false alarms.

mAP@0.5 over both bands: **0.311**

**eval — eval clip, Pexels 32179597: every 3rd frame (10 per second), whole frame**

| Metric | 0-200 m | 200-400 m |
|---|---|---|
| Ground-truth vehicles (boxes) | 795 | 0 |
| Detection rate, TP / (TP + FN) | 0.74 | – |
| Precision, TP / (TP + FP) | 0.67 | 0.00 |
| False alarms / min, FP × 60 / N_frames | 56.1 | 11.2 |
| Time to first detection, mean (s) | 0.54 | – |
| Vehicles (tracks) / never detected | 11 / 1 | 0 / 0 |
| AP@0.5 | 0.652 | – |

N_frames = 306. Boxes that would be beyond 400 m by their size: 0 ground-truth vehicles, 227 false alarms.

**eval_far_roi — extra clip for 200-400 m, Pexels 5356780: every 10th frame (2.5 per second) of the first 15 s, centre 1920x1080 window of the 4096x2160 frame**

| Metric | 0-200 m | 200-400 m |
|---|---|---|
| Ground-truth vehicles (boxes) | 735 | 417 |
| Detection rate, TP / (TP + FN) | 0.09 | 0.01 |
| Precision, TP / (TP + FP) | 1.00 | 0.56 |
| False alarms / min, FP × 60 / N_frames | 0.0 | 6.3 |
| Time to first detection, mean (s) | 1.18 | 2.00 |
| Vehicles (tracks) / never detected | 97 / 73 | 92 / 90 |
| AP@0.5 | 0.346 | 0.129 |

N_frames = 38. Boxes that would be beyond 400 m by their size: 12 ground-truth vehicles, 0 false alarms.

**If the field of view were different** (same detections, only the band of each box changes)

| FOV | vehicles 0-200 / 200-400 m | detection rate | precision | false alarms / min |
|---|---|---|---|---|
| 73° | 1530 / 417 | 0.43 / 0.01 | 0.70 / 0.08 | 49.9 / 10.6 |
| 66° | 1208 / 726 | 0.53 / 0.03 | 0.70 / 0.29 | 48.3 / 10.5 |
| 78° | 1725 / 229 | 0.38 / 0.00 | 0.70 / 0.00 | 50.2 / 11.0 |
