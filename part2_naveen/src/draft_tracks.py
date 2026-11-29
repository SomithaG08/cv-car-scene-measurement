"""Draft track annotations for CVAT: a large YOLO + BoT-SORT on the tracking-ground-truth segment.

A person then corrects the draft in CVAT (fix ID switches, add missed boxes, delete false ones).
Run from the project root:  python -m src.draft_tracks
"""
import zipfile

import cv2
import pandas as pd
from ultralytics import YOLO

from . import config as C
from . import utils as U


def main():
    info = U.video_info(C.MAIN_CLIP)
    a = int(C.TRACK_GT_SPAN[0] * info["fps"])
    b = min(int(C.TRACK_GT_SPAN[1] * info["fps"]), info["n_frames"])
    out_dir = C.ROOT / "data" / "annotation_upload"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cut the segment into its own video so CVAT frame 1 = video frame a.
    seg = out_dir / "track_gt_segment.mp4"
    vw = cv2.VideoWriter(str(seg), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], (info["width"], info["height"]))
    for _, f in U.iter_frames(C.MAIN_CLIP, a, b):
        vw.write(f)
    vw.release()

    # 2. Track with the large model.
    model = YOLO("yolo11x.pt")
    rows = []
    for k, r in enumerate(model.track(str(seg), stream=True, imgsz=960, conf=0.25, classes=list(C.COCO_TO_CAR), agnostic_nms=True,
                                      tracker="botsort.yaml", persist=True, verbose=False)):
        if r.boxes.id is None:
            continue
        for (x1, y1, x2, y2), tid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
            rows.append((k + a, tid, x1, y1, x2, y2))
    tracks = pd.DataFrame(rows, columns=["frame", "id", "x1", "y1", "x2", "y2"])

    # 3. Write MOT 1.1 zip for CVAT (gt/gt.txt + gt/labels.txt).
    draft = C.ANN / "tracking" / "draft_gt.txt"
    U.tracks_to_mot(tracks, draft, frame_offset=a)
    with zipfile.ZipFile(out_dir / "cvat_mot_draft.zip", "w") as z:
        z.write(draft, "gt/gt.txt")
        z.writestr("gt/labels.txt", "car\n")
    print(f"frames {a}..{b - 1}, {tracks.id.nunique()} draft tracks, {len(tracks)} boxes")


if __name__ == "__main__":
    main()
