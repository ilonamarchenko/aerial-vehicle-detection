"""Train the cut-down YOLO11 on the tile dataset, from random weights.
The best epoch on the validation tiles (training clips only) is kept as best.pt.

Usage: python detector/train.py --data data/dataset/dataset.yaml --model detector/yolo11-p34.yaml --epochs 150
"""
import argparse
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset/dataset.yaml")
    ap.add_argument("--model", default="detector/yolo11-p34.yaml")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training tiles (smoke test)")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    model = YOLO(args.model, task="detect")
    n = sum(p.numel() for p in model.model.parameters())
    print(f"{args.model}: {n:,} parameters")
    assert n < 500_000, "over the 500k limit"

    model.train(
        data=os.path.abspath(args.data), epochs=args.epochs, imgsz=640, batch=args.batch, device=args.device,
        workers=args.workers, fraction=args.fraction, pretrained=False, seed=0,
        project=os.path.abspath(args.project), name=args.name or os.path.basename(args.model)[:-5], exist_ok=True,
        # augmentation: a drone can see a road from any side, so flips in both directions;
        # tiles are already cut at several scales, random scale fills the gaps between them
        fliplr=0.5, flipud=0.5, scale=0.5, mosaic=1.0, close_mosaic=10,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=0.0, translate=0.1,
        patience=0, plots=False, amp=True,
    )


if __name__ == "__main__":
    main()
