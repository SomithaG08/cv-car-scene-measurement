"""Short fine-tuning demo (a few minutes on a laptop CPU), for showing fine-tuning live.

It rebuilds the YOLO dataset from the video and our labels if needed (same frames, same time split as
notebooks 02/02b), fine-tunes YOLO11n for a few epochs, and scores the new model and our saved fine-tuned model
on the same 50 test frames.

    python -m src.finetune_demo                      # 3 epochs
    python -m src.finetune_demo --epochs 5 --imgsz 480
    python -m src.finetune_demo --freeze 10          # freeze the backbone: faster, fewer weights change
    python -m src.finetune_demo --lr0 0.001          # smaller learning rate
"""
import argparse
import shutil
import time

import cv2
import pandas as pd
from ultralytics import YOLO

from . import config as C
from . import utils as U


def build_dataset():
    yaml_path = C.DATASET / "data.yaml"
    if yaml_path.exists():
        return yaml_path
    split = pd.read_csv(C.ANN / "detection" / "split.csv")
    wanted = dict(zip(split.frame, zip(split.image, split.part)))
    for part in ["train", "val", "test"]:
        (C.DATASET / "images" / part).mkdir(parents=True, exist_ok=True)
        (C.DATASET / "labels" / part).mkdir(parents=True, exist_ok=True)
    for i, frame in U.iter_frames(C.MAIN_CLIP):
        if i in wanted:
            name, part = wanted[i]
            cv2.imwrite(str(C.DATASET / "images" / part / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lab = name.replace(".jpg", ".txt")
            shutil.copy(C.ANN / "detection" / "labels" / lab, C.DATASET / "labels" / part / lab)
        if i > max(wanted):
            break
    yaml_path.write_text(f"path: {C.DATASET.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                         "names:\n  0: car\n")
    print("dataset built in", C.DATASET.relative_to(C.ROOT))
    return yaml_path


def score(weights, data, imgsz):
    m = YOLO(str(weights)).val(data=str(data), split="test", imgsz=imgsz, batch=8, verbose=False, plots=False)
    return round(m.box.map50, 3), round(m.box.map, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=C.IMGSZ)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--freeze", type=int, default=0, help="number of first layers to freeze (10 = backbone)")
    ap.add_argument("--lr0", type=float, default=0.01, help="initial learning rate")
    a = ap.parse_args()

    data = build_dataset()
    t0 = time.time()
    YOLO("yolo11n.pt").train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, freeze=a.freeze,
                             lr0=a.lr0, warmup_epochs=min(1.0, a.epochs / 3), workers=0, seed=0, project=str(C.ROOT / "runs"), name="demo",
                             exist_ok=True, plots=False, verbose=False)
    minutes = (time.time() - t0) / 60
    new = C.ROOT / "runs" / "demo" / "weights" / "best.pt"
    print(f"\ntrained {a.epochs} epochs in {minutes:.1f} min (freeze={a.freeze}, lr0={a.lr0}, imgsz={a.imgsz})")
    print("scoring on the 50 test frames (37-55 s, never used in training)...")
    n50, n95 = score(new, data, a.imgsz)
    s50, s95 = score(C.MODELS / "yolo11n_finetuned.pt", data, C.IMGSZ)
    print(f"\n{'model':38s} mAP50   mAP50-95")
    print(f"{'this demo (' + str(a.epochs) + ' epochs)':38s} {n50:<7} {n95}")
    print(f"{'our saved fine-tuned model (~30 ep.)':38s} {s50:<7} {s95}")
    print(f"\nUse the new weights live:  python -m src.run --weights {new.relative_to(C.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
