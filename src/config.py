"""Shared settings for every notebook: paths, the counting line, the time split.

Change a value here once and every notebook picks it up.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data" / "videos"
FRAMES = ROOT / "data" / "frames"          # extracted frames (not in Git, rebuilt by notebook 02)
DATASET = ROOT / "data" / "yolo_dataset"   # YOLO folder layout built by notebook 02 (not in Git)
ANN = ROOT / "annotations"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
MODELS = ROOT / "models"

MAIN_CLIP = VIDEOS / "main.mp4"   # night roundabout, ~55 s (Drive file 1.mp4)
HARD_CLIP = VIDEOS / "hard.mp4"   # same roundabout, other angle, moving camera (Drive file 2.mp4)
DAY_CLIP = VIDEOS / "day.mp4"     # optional: same scene in daylight (added later)

# ---- The question ---------------------------------------------------------
# How many cars cross the counting line, in each direction, during the clip?
# "car" = any passenger car, SUV or van. Motorbikes, bikes and buses are not counted.
CLASS_NAMES = ["car"]
COCO_TO_CAR = {2: 0, 7: 0}  # COCO "car" and "truck" (vans are often called truck) -> our "car"

# ---- Time split for the detector (seconds in the main clip) ---------------
# Frames next to each other look alike, so train and test come from different minutes,
# with a gap between them so no test frame is a near copy of a training frame.
TRAIN_SPAN = (0.0, 33.0)
GAP_SPAN = (33.0, 37.0)
TEST_SPAN = (37.0, 55.0)
N_TRAIN = 150
# The last training frames (28–33 s) are kept as a validation set to pick the best epoch,
# so the test frames are never used for any choice.
VAL_FROM_S = 28.0
N_TEST = 50

# ---- Tracking ground truth --------------------------------------------------
TRACK_GT_SPAN = (25.0, 55.0)   # 30 s annotated as tracks in CVAT

# ---- Inference size -------------------------------------------------------
IMGSZ = 640
CONF = 0.25

# ---- Counting line, as fractions of the frame width / height ----
# Traffic crosses the roundabout from left to right and right to left, so the line is
# vertical and covers the road only (not the sky or buildings). It sits at 72 % of the width, where cars
# move sideways (entering from the right road, or leaving by the right exit). In the middle of the frame
# many cars drive straight toward the camera along the line, which makes crossings ambiguous.
# Fractions let the same setting work on clips of another size (main: 576 x 1024 -> x = 414, y = 570..800).
LINE_X_FRAC = 0.72
LINE_Y_FRAC = (0.557, 0.781)
DIRECTIONS = ("L->R", "R->L")
