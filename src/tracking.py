"""Detect once, track many times.

Running YOLO is the slow part. To compare trackers and settings fairly and quickly, we run the detector once
per video, keep all boxes (conf >= 0.1), and replay the tracker (ByteTrack or BoT-SORT from ultralytics) over
the cached boxes. The result is the same as model.track(), without re-running the network for every setting.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import ROOT as ULTRA_ROOT
from ultralytics.utils import IterableSimpleNamespace

from . import config as C
from . import utils as U


def detect_video(weights, video, classes=None, conf=0.1, imgsz=None):
    """Return (list of (N, 6) arrays [x1, y1, x2, y2, conf, cls] per frame, detector fps)."""
    model = YOLO(str(weights))
    dets, t0 = [], time.time()
    for r in model.predict(str(video), stream=True, imgsz=imgsz or C.IMGSZ, conf=conf, classes=classes, agnostic_nms=True, verbose=False):
        dets.append(r.boxes.data.cpu().numpy().copy())
    return dets, len(dets) / (time.time() - t0)


def tracker_config(base="bytetrack", **overrides):
    cfg = yaml.safe_load(open(ULTRA_ROOT / "cfg" / "trackers" / f"{base}.yaml"))
    cfg.update(overrides)
    return cfg


def track_cached(dets, cfg, video):
    """Replay a tracker over cached detections. Returns (tracks table, tracker-only fps)."""
    info = U.video_info(video)
    shape = (info["height"], info["width"])
    args = IterableSimpleNamespace(**cfg)
    tracker = BYTETracker(args) if cfg["tracker_type"] == "bytetrack" else BOTSORT(args)
    need_img = cfg["tracker_type"] == "botsort" and cfg.get("gmc_method", "none") != "none"
    frames = U.iter_frames(video) if need_img else None
    rows, t0 = [], time.time()
    for i, d in enumerate(dets):
        img = next(frames)[1] if need_img else None
        out = tracker.update(Boxes(d, shape).cpu().numpy(), img)
        for x1, y1, x2, y2, tid, *_ in out:
            rows.append((i, int(tid), x1, y1, x2, y2))
    tr = pd.DataFrame(rows, columns=["frame", "id", "x1", "y1", "x2", "y2"])
    return tr, len(dets) / (time.time() - t0)
