"""Build the tracking ground truth in code, from the large-model draft (YOLO11x + BoT-SORT).

Three automatic repairs, then a person checks the result on a review video and lists the remaining fixes in
`annotations/tracking/fixes.csv` (applied by `apply_fixes`):

1. stitch:   a track that ends and a track that starts soon after, where the first one was heading, are the
             same car (constant-velocity prediction over the gap, IoU check).
2. fill:     missing frames inside a track are filled by linear interpolation (what CVAT does between key
             frames).
3. drop:     tracks shorter than 0.5 s are flicker (a light, a reflection) and are removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import utils as U


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def stitch(tracks: pd.DataFrame, max_gap=45, min_iou=0.3):
    """Merge track pairs (end of A, start of B) when B starts where A was heading. Returns tracks and merges."""
    t = tracks.sort_values(["id", "frame"]).copy()
    merges = []
    changed = True
    while changed:
        changed = False
        ends = {i: g.iloc[-min(5, len(g)):] for i, g in t.groupby("id")}
        starts = {i: g.iloc[0] for i, g in t.groupby("id")}
        best = None
        for a, tail in ends.items():
            last = tail.iloc[-1]
            n = len(tail)
            v = ((tail.iloc[-1][["x1", "y1", "x2", "y2"]].values - tail.iloc[0][["x1", "y1", "x2", "y2"]].values)
                 / max(tail.iloc[-1].frame - tail.iloc[0].frame, 1)) if n > 1 else np.zeros(4)
            for b, first in starts.items():
                gap = first.frame - last.frame
                if b == a or not (0 < gap <= max_gap):
                    continue
                pred = last[["x1", "y1", "x2", "y2"]].values + v * gap
                o = _iou(pred, first[["x1", "y1", "x2", "y2"]].values)
                if o >= min_iou and (best is None or o - gap / 1000 > best[0]):
                    best = (o - gap / 1000, a, b, int(gap), round(o, 2))
        if best:
            _, a, b, gap, o = best
            t.loc[t.id == b, "id"] = a
            merges.append(dict(kept_id=a, merged_id=b, gap_frames=gap, iou_at_gap=o))
            changed = True
    return t, pd.DataFrame(merges)


def fill(tracks: pd.DataFrame, max_gap=45):
    """Linear interpolation of missing frames inside each track (gaps up to max_gap frames)."""
    out = []
    for i, g in tracks.sort_values("frame").groupby("id"):
        g = g.drop_duplicates("frame").set_index("frame")[["x1", "y1", "x2", "y2"]]
        full = g.reindex(range(g.index.min(), g.index.max() + 1))
        gaps = full.x1.isna().astype(int).groupby(full.x1.notna().cumsum()).transform("sum")
        full = full.interpolate(limit_area="inside")
        full = full[(gaps <= max_gap) | g.reindex(full.index).x1.notna()]
        full["id"] = i
        out.append(full.reset_index().rename(columns={"index": "frame"}))
    return pd.concat(out, ignore_index=True)[["frame", "id", "x1", "y1", "x2", "y2"]]


def drop_short(tracks: pd.DataFrame, min_frames=15):
    n = tracks.groupby("id").size()
    keep = n[n >= min_frames].index
    return tracks[tracks.id.isin(keep)].copy(), sorted(set(n.index) - set(keep))


def apply_fixes(tracks: pd.DataFrame, fixes: pd.DataFrame) -> pd.DataFrame:
    """fixes.csv columns: action, id, other_id, frame
    - merge  id other_id     : other_id becomes id (the gap between them is interpolated)
    - delete id              : remove the whole track
    - split  id frame        : from `frame` on, the track gets a new id
    - cut    id frame        : remove the track's boxes from `frame` on
    """
    t = tracks.copy()
    nxt = int(t.id.max()) + 1
    for f in fixes.itertuples():
        if f.action == "merge":
            t.loc[t.id == int(f.other_id), "id"] = int(f.id)
            # same car: fill the gap between the two pieces by interpolation (like CVAT between key frames)
            one = fill(t[t.id == int(f.id)], max_gap=10_000)
            t = pd.concat([t[t.id != int(f.id)], one], ignore_index=True)
        elif f.action == "delete":
            t = t[t.id != int(f.id)]
        elif f.action == "split":
            t.loc[(t.id == int(f.id)) & (t.frame >= int(f.frame)), "id"] = nxt
            nxt += 1
        elif f.action == "cut":
            t = t[~((t.id == int(f.id)) & (t.frame >= int(f.frame)))]
    return t
