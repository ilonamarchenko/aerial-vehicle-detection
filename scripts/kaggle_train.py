# Kaggle driver: export training frames, cut tiles, train the final model on the hand-checked labels.
import glob, os, shutil, subprocess, sys, time

EPOCHS = os.environ.get("TRAIN_EPOCHS", "150")
MODELS = ["yolo11-p34"]

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.225"], check=True)
import torch

def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, pattern
    return hits[0]

code = os.path.dirname(find("make_dataset.py"))
labels = os.path.dirname(os.path.dirname(find("train_A/*.txt")))
print("code", code, "| labels", labels, "| gpus", torch.cuda.device_count(), flush=True)

t0 = time.time()
subprocess.run([sys.executable, f"{code}/prelabel.py", "--frames-out", "/tmp/frames",
                "--clips", "train_A", "train_B", "train_C", "train_D"], check=True)
subprocess.run([sys.executable, f"{code}/make_dataset.py", "--frames", "/tmp/frames", "--labels", labels,
                "--out", "/tmp/dataset"], check=True)
shutil.copy("/tmp/dataset/val_frames.txt", "/kaggle/working/val_frames.txt")
print(f"dataset ready in {time.time() - t0:.0f} s", flush=True)

n_gpu = max(1, torch.cuda.device_count())
procs = []
for i, m in enumerate(MODELS):
    log = open(f"/kaggle/working/{m}.log", "w")
    procs.append((m, subprocess.Popen(
        [sys.executable, f"{code}/train.py", "--data", "/tmp/dataset/dataset.yaml", "--model", f"{code}/{m}.yaml",
         "--epochs", EPOCHS, "--batch", "64", "--device", str(i % n_gpu), "--workers", "4",
         "--project", "/kaggle/working/runs"], stdout=log, stderr=subprocess.STDOUT)))
while any(p.poll() is None for _, p in procs):
    time.sleep(300)
    for m, _ in procs:
        csv = f"/kaggle/working/runs/{m}/results.csv"
        if os.path.exists(csv):
            rows = open(csv).read().strip().splitlines()
            print(f"{time.time() - t0:6.0f}s {m}: epoch {len(rows) - 1} | {rows[-1][:160]}", flush=True)
for m, p in procs:
    print(m, "exit code", p.returncode, flush=True)
    csv = f"/kaggle/working/runs/{m}/results.csv"
    if os.path.exists(csv):
        print(open(csv).read().splitlines()[0]); print(open(csv).read().splitlines()[-1])
print(f"total {time.time() - t0:.0f} s")
