"""Live run of the full pipeline: detector -> tracker -> line count, with a window showing the result.

Examples (from the project folder):
    python -m src.run                                   # main clip, fine-tuned model, tuned tracker
    python -m src.run --video data/videos/hard.mp4      # the hard clip
    python -m src.run --weights yolo11n.pt              # pretrained model instead of fine-tuned
    python -m src.run --conf 0.5                        # change a setting and predict the effect first
    python -m src.run --tracker bytetrack --track_buffer 5 --match_thresh 0.6
    python -m src.run --no-show --save data/outputs/run.mp4
Press q to stop the window.
"""
import argparse
import time
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from . import config as C
from . import utils as U


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=str(C.MAIN_CLIP))
    ap.add_argument("--weights", default=str(C.MODELS / "yolo11n_finetuned.pt"))
    ap.add_argument("--tracker", default=None, help="bytetrack or botsort (default: the tuned one)")
    ap.add_argument("--conf", type=float, default=0.1, help="detector confidence kept for the tracker")
    ap.add_argument("--imgsz", type=int, default=C.IMGSZ)
    ap.add_argument("--track_buffer", type=int)
    ap.add_argument("--match_thresh", type=float)
    ap.add_argument("--new_track_thresh", type=float)
    ap.add_argument("--track_high_thresh", type=float)
    ap.add_argument("--save", default=None, help="path of an output .mp4")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()

    best = C.ROOT / "trackers" / "best_tracker.yaml"
    cfg = yaml.safe_load(open(best)) if best.exists() else {}
    if a.tracker and a.tracker != cfg.get("tracker_type"):
        from ultralytics.utils import ROOT as UR
        cfg = yaml.safe_load(open(UR / "cfg" / "trackers" / f"{a.tracker}.yaml"))
    for k in ["track_buffer", "match_thresh", "new_track_thresh", "track_high_thresh"]:
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    cfg_path = C.ROOT / "trackers" / "_live.yaml"
    cfg_path.parent.mkdir(exist_ok=True)
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    print("tracker settings:", {k: cfg[k] for k in ["tracker_type", "track_high_thresh", "new_track_thresh",
                                                     "track_buffer", "match_thresh"]})

    info = U.video_info(a.video)
    W, H = info["width"], info["height"]
    x, y0, y1 = U.line_pixels(W, H)
    lc = U.LineCounter(x, y0, y1)
    model = YOLO(a.weights)
    pretrained = len(model.names) > 1          # COCO model (80 classes) vs our one-class "car" model
    classes = list(C.COCO_TO_CAR) if pretrained else None
    vw = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], (W, H)) if a.save else None

    t0 = time.time()
    for i, r in enumerate(model.track(a.video, stream=True, imgsz=a.imgsz, conf=a.conf, classes=classes, agnostic_nms=True,
                                      tracker=str(cfg_path), persist=True, verbose=False)):
        frame = r.orig_img.copy()
        if r.boxes.id is not None:
            for (x1, y1_, x2, y2), tid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
                lc.update(i, tid, (x1 + x2) / 2, (y1_ + y2) / 2)
                cv2.rectangle(frame, (int(x1), int(y1_)), (int(x2), int(y2)), (255, 120, 0), 2)
                cv2.putText(frame, str(tid), (int(x1), int(y1_) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 120, 0), 2)
        U.draw_line(frame)
        done = {d: sum(1 for f, _, dd in lc.events if dd == d and f <= i) for d in C.DIRECTIONS}
        fps = (i + 1) / (time.time() - t0)
        cv2.putText(frame, f"L->R {done['L->R']}  R->L {done['R->L']}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        cv2.putText(frame, f"{fps:.0f} fps", (10, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if vw:
            vw.write(frame)
        if not a.no_show:
            cv2.imshow("pipeline", cv2.resize(frame, (W * 800 // H, 800)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if vw:
        vw.release()
    cv2.destroyAllWindows()
    print(f"final count: {lc.totals()}   ({fps:.1f} fps)")


if __name__ == "__main__":
    main()
