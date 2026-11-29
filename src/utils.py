"""Small helpers shared by the notebooks: video reading, the line counter, MOT files, drawing."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- video
def video_info(path) -> dict:
    """Frame count, fps and upright frame size (OpenCV applies the phone's rotation flag)."""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    info = dict(
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        fps=cap.get(cv2.CAP_PROP_FPS),
        height=frame.shape[0],
        width=frame.shape[1],
    )
    cap.release()
    info["duration_s"] = info["n_frames"] / info["fps"]
    return info


def iter_frames(path, start: int = 0, end: int | None = None, step: int = 1):
    """Yield (frame_index, BGR frame) from start to end (end excluded)."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start
    while end is None or i < end:
        ok, frame = cap.read()
        if not ok:
            break
        if (i - start) % step == 0:
            yield i, frame
        i += 1
    cap.release()


def read_frame(path, index: int):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# ---------------------------------------------------------------- the line
def line_pixels(width: int, height: int):
    """Counting line in pixels for a frame of this size: (x, y_top, y_bottom)."""
    x = int(C.LINE_X_FRAC * width)
    y0, y1 = (int(f * height) for f in C.LINE_Y_FRAC)
    return x, y0, y1


@dataclass
class LineCounter:
    """Counts objects that cross a vertical line segment, using the side they start and end on.

    Rule (the same one a person uses when counting by hand): a car is counted when it is first seen on
    one side of the line and last seen on the other side, and it crossed the line inside the segment's
    vertical range (the road). The direction goes from the start side to the end side. A car that crosses
    and comes back is not counted, and a car is never counted twice.
    """

    x: int
    y0: int
    y1: int
    first_side: dict = field(default_factory=dict)
    last_side: dict = field(default_factory=dict)
    flip_frame: dict = field(default_factory=dict)   # track id -> frame of its last crossing on the road

    def update(self, frame_idx: int, track_id, cx: float, cy: float):
        side = 1 if cx >= self.x else -1
        prev = self.last_side.get(track_id)
        self.first_side.setdefault(track_id, side)
        self.last_side[track_id] = side
        if prev is not None and prev != side and self.y0 <= cy <= self.y1:
            self.flip_frame[track_id] = frame_idx

    @property
    def events(self):
        out = []
        for tid, f in self.flip_frame.items():
            a, b = self.first_side[tid], self.last_side[tid]
            if a != b:
                out.append((f, tid, "L->R" if b > a else "R->L"))
        return sorted(out)

    def totals(self) -> dict:
        out = {d: 0 for d in C.DIRECTIONS}
        for _, _, d in self.events:
            out[d] += 1
        return out


def count_tracks(tracks: pd.DataFrame, width: int, height: int, frame_range=None):
    """Run the line counter over a tracks table (frame, id, x1, y1, x2, y2).

    frame_range=(a, b) keeps only crossings that happen in frames a..b-1, which lets us score
    the held-out part of the clip on its own.
    """
    x, y0, y1 = line_pixels(width, height)
    lc = LineCounter(x, y0, y1)
    for r in tracks.sort_values("frame").itertuples():
        lc.update(r.frame, r.id, (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2)
    ev = pd.DataFrame(lc.events, columns=["frame", "id", "direction"])
    if frame_range is not None:
        ev = ev[(ev.frame >= frame_range[0]) & (ev.frame < frame_range[1])]
    totals = {d: int((ev.direction == d).sum()) for d in C.DIRECTIONS}
    return totals, ev


def count_error(pred: dict, truth: dict) -> dict:
    """Absolute error per direction, total absolute error, and error in percent of the true total."""
    err = {f"err {d}": abs(pred[d] - truth[d]) for d in C.DIRECTIONS}
    total_true = sum(truth.values())
    err["abs_error"] = sum(err.values())
    err["pct_error"] = round(100 * err["abs_error"] / max(total_true, 1), 1)
    return err


# ---------------------------------------------------------------- MOT format
MOT_COLS = ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]


def tracks_to_mot(tracks: pd.DataFrame, path, frame_offset: int = 0):
    """Write tracks as MOTChallenge text (frames are 1-based in the file)."""
    m = pd.DataFrame({
        "frame": tracks.frame - frame_offset + 1,
        "id": tracks.id.astype(int),
        "x": tracks.x1.round(1), "y": tracks.y1.round(1),
        "w": (tracks.x2 - tracks.x1).round(1), "h": (tracks.y2 - tracks.y1).round(1),
        "conf": 1, "cls": 1, "vis": 1,
    })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    m.sort_values(["frame", "id"]).to_csv(path, header=False, index=False)


def read_mot(path, frame_offset: int = 0) -> pd.DataFrame:
    """Read a MOT gt.txt back into the tracks table used everywhere (0-based video frames)."""
    m = pd.read_csv(path, header=None)
    m = m.iloc[:, :9]
    m.columns = MOT_COLS
    return pd.DataFrame({
        "frame": m.frame.astype(int) - 1 + frame_offset,
        "id": m.id.astype(int),
        "x1": m.x, "y1": m.y, "x2": m.x + m.w, "y2": m.y + m.h,
    })


# ---------------------------------------------------------------- drawing
def draw_line(img, color=(0, 255, 255)):
    h, w = img.shape[:2]
    x, y0, y1 = line_pixels(w, h)
    cv2.line(img, (x, y0), (x, y1), color, 3)
    return img


def draw_boxes(img, boxes, labels=None, color=(0, 255, 0)):
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = (int(v) for v in b[:4])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if labels is not None:
            cv2.putText(img, str(labels[i]), (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def show(img, title=None, size=6):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(size, size * img.shape[0] / img.shape[1]))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


def blur_faces_and_plates(img, boxes):
    """Blur given regions (used before showing frames at the defense)."""
    out = img.copy()
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = (int(v) for v in (x1, y1, x2, y2))
        roi = out[y1:y2, x1:x2]
        if roi.size:
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (31, 31), 0)
    return out


def match_crossings(events: pd.DataFrame, hand: pd.DataFrame, fps: float, tol_s: float = 1.5):
    """Match predicted crossings (frame or time_s, direction) to hand-counted ones (same direction, within tol_s).

    Returns (matched, missed, false) counts. Count errors can cancel out (one missed L->R + one false L->R
    gives a perfect L->R total); this shows the real number of mistakes.
    """
    times = events.time_s if "time_s" in events else events.frame / fps
    used, matched = set(), 0
    for t, d in zip(times, events.direction):
        cand = hand[(hand.direction == d) & ((hand.time_s - t).abs() <= tol_s) & ~hand.index.isin(used)]
        if len(cand):
            used.add((cand.time_s - t).abs().idxmin()); matched += 1
    return matched, len(hand) - len(used), len(events) - matched
