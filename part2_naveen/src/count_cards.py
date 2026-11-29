"""Crossing cards: for each candidate crossing, three zoomed frames (1 s before, at, 1 s after) with the line.

A person confirms the count by looking at the cards instead of watching the whole video.
    python -m src.count_cards            -> data/review/cards_main.jpg, cards_hard.jpg
"""
import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import utils as U


def card(video, t, label, crop):
    info = U.video_info(video)
    tiles = []
    for dt in (-1.0, 0.0, 1.0):
        f = int(np.clip((t + dt) * info["fps"], 0, info["n_frames"] - 1))
        img = U.draw_line(U.read_frame(video, f))
        h, w = img.shape[:2]
        y0, y1, x0, x1 = int(crop[0] * h), int(crop[1] * h), int(crop[2] * w), int(crop[3] * w)
        c = cv2.resize(img[y0:y1, x0:x1], (300, int(300 * (y1 - y0) / (x1 - x0))))
        cv2.putText(c, f"{t + dt:.1f}s", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(c)
    row = np.hstack(tiles)
    bar = np.full((34, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return np.vstack([bar, row])


def sheet(video, events, path, crop):
    cards = [card(video, r.t, f"#{r.n}  t={r.t}s  {r.dir}  {r.label}", crop) for r in events.itertuples()]
    cards += [np.zeros_like(cards[0])] * (len(cards) % 2)
    rows = [np.hstack([cards[i], np.full((cards[0].shape[0], 12, 3), 255, np.uint8), cards[i + 1]])
            for i in range(0, len(cards), 2)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


CROPS = {"main": (0.50, 0.82, 0.40, 1.0), "hard": (0.40, 0.92, 0.30, 1.0)}

if __name__ == "__main__":
    cand = pd.read_csv(C.ANN / "counts" / "candidates.csv")
    for clip, video in [("main", C.MAIN_CLIP), ("hard", C.HARD_CLIP)]:
        ev = cand[cand["clip"] == clip].reset_index(drop=True)
        sheet(video, ev, C.ROOT / "data" / "review" / f"cards_{clip}.jpg", CROPS[clip])
    print("cards written")
