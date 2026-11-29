# Counting cars at a roundabout: from our own footage to a number we can trust

Computer Vision course project · EPITA · **Team 4**

## 1. The question

> **How many cars cross the counting line, in each direction (L→R, R→L), during the clip?**

- **Scene:** a roundabout in Paris at night, filmed with a phone on a fixed position (hand-held, so it drifts slowly).
- **Car** = passenger car, SUV or van. Motorbikes, bikes and buses are not counted.
- **Counting rule** (same for the hand count and the pipeline): a car counts if it is first seen on one
  side of the yellow line and last seen on the other side. A car that crosses and comes back is not counted.
- **The line** is vertical at 72 % of the frame width, over the road only. In the middle of the frame many
  cars drive straight toward the camera *along* the line, which makes crossings ambiguous. At 72 % cars move
  sideways (in from the right road, or out by the right exit), so a crossing is clear.

## 2. The data

| Clip | Content | Length | Size, fps | Use |
|---|---|---|---|---|
| `main.mp4` (Drive `1.mp4`) | roundabout, night, almost fixed camera | 55 s | 576×1024, 30 fps | training, tuning, evaluation |
| `hard.mp4` (Drive `2.mp4`) | same roundabout, other angle, camera pans, motion blur | 33 s | 464×832, 60 fps | kept aside, run once at the end |


The videos are **not** in this repository (privacy). They are shared by link:
**https://drive.google.com/drive/folders/1OvUSX7dfVX2ZtUtbpRVtehLtb3JlKLul?usp=sharing**
(`1.mp4` = main clip, `2.mp4` = hard clip). Download them into `data/videos/` as `main.mp4` and `hard.mp4` to run
the notebooks.

**Ground truth** (built in code, checked by people: notebook `02b`, procedure in `ANNOTATION_GUIDE.md`)

| What | How | File |
|---|---|---|
| Detection boxes | 200 frames: 150 for training (0–33 s), 50 for test (37–55 s), 4 s gap between them. Pre-labelled with YOLO11x (960 px, class-agnostic NMS), every frame reviewed on numbered sheets, each correction written in `corrections.csv` and applied in code | `annotations/detection/labels/`, `split.csv`, `corrections.csv`, `correction_stats.json`, `leak_check.csv` |
| Tracks | 30 s (25–55 s): YOLO11x + BoT-SORT draft, broken tracks stitched, gaps interpolated, flicker dropped (`src/gt_tracks.py`), then reviewed on a video with IDs; fixes in `fixes.csv`. MOT format | `annotations/tracking/gt.txt`, `track_stats.json` |
| The true count | every candidate crossing from every method drawn as a 3-frame card and checked frame by frame (`src/count_cards.py`); cross-checked with the track ground truth (all 10 crossings in 25–55 s agree) | `annotations/counts/hand_count.csv`, `hand_count_hard.csv`, `candidates.csv` |

**Why a time split?** Two frames 1/30 s apart are almost the same picture. A random split puts near copies of
training frames in the test set and makes the mAP look better than it is. Train frames come from 0–33 s, test
frames from 37–55 s. The last training frames (28–33 s) are used as validation to pick the best epoch, so the
test frames are never used for any choice.
**Leak check** (`leak_check.csv`): for every test frame we find the closest training frame. Its pixel distance is
about 4.5× the distance between two neighbouring training frames, and it is always more than 6 s earlier: no
test frame has a twin in training.

**Annotation rules** (written before annotating, as the course asks for borderline cases): every car gets a box,
even small, cut by the frame edge or half hidden behind the Christmas tree; the box touches the car on all four
sides; vans and SUVs are cars; motorbikes, bikes, buses and people get no box; a far car gets a box when its body
is visible, not only its lights; tiny cars on the streets behind the roundabout (smaller than about 20 px, around
the traffic lights) get no box, because they are too small to box reliably and never reach the counting line. Every frame was reviewed, and a second member checked the sheets again.

## 3. The pipeline

```
video ──► 1. classical baseline: MOG2 background subtraction ─► contours ─► centroid tracker ─┐
      │                                                                                       ├─► line count
      └─► 2. YOLO11n (fine-tuned on our frames) ─► 3. ByteTrack / BoT-SORT (tuned) ──────────┘
      └─► 5. multimodal LLM (Gemini): frames + the rule in one request ─► count
```

| Notebook | Stage |
|---|---|
| `01_classical_baseline` | the course pipeline (Part 1, slides 55–56): MOG2 → threshold 200 → elliptic opening → contours → area filter → nearest-centre link → first/last position; plus a closing for cars at night; where it fails; settings varied |
| `02_frames_and_annotation` | frame selection, time split, leak check |
| `02b_ground_truth` | YOLO11x pre-labels, review sheets, corrections applied in code, YOLO dataset; track ground truth (stitch, interpolate, review video, fixes); check against the hand count |
| `03_detector_finetune` | fine-tune YOLO11n; mAP of pretrained vs fine-tuned on the 50 test frames; confidence threshold chosen on validation by F1; counting error per frame; conf × NMS grid; worst test frames |
| `04_tracking` | ByteTrack vs BoT-SORT, tuning `track_buffer`, `match_thresh`, `new_track_thresh`; IDF1 / MOTA |
| `05_measure_and_llm` | line count of every method, per-crossing check, Gemini baseline, results table, demo video |
| `06_hard_clip_and_errors` | stage blamed for each error, the hard clip run unchanged, why it drops |

Shared code is in `src/` (`config.py` holds every setting: paths, line, split, image size).
**Live run:** `python -m src.run` (options: `--video`, `--weights`, `--conf`, `--tracker`, `--track_buffer`,
`--match_thresh`, …).

## 4. Results


### Detection (50 test frames, 37–55 s)

| model                          |   mAP50 |   mAP50_95 |   precision |   recall |   fps_cpu |
|:-------------------------------|--------:|-----------:|------------:|---------:|----------:|
| pretrained YOLO11n (car+truck) |   0.932 |      0.762 |       0.89  |    0.861 |      17.5 |
| fine-tuned YOLO11n             |   0.816 |      0.574 |       0.619 |    0.795 |      17.5 |

Confidence threshold chosen on the validation frames (best F1), then the test frames read once
(course, Part 3 slides 34–35). Counting error = |boxes − cars| per frame:

| model                          |   conf | chosen_on   |   precision |   recall |    F1 |   counting_error_per_frame |   frames_counted_exactly_pct |
|:-------------------------------|-------:|:------------|------------:|---------:|------:|---------------------------:|-----------------------------:|
| pretrained YOLO11n (car+truck) |   0.2  | validation  |       0.815 |    0.907 | 0.859 |                       0.5  |                           56 |
| pretrained YOLO11n (car+truck) |   0.9  | contrast    |       1     |    0.053 | 0.101 |                       2.86 |                            0 |
| fine-tuned YOLO11n             |   0.35 | validation  |       0.676 |    0.762 | 0.717 |                       0.78 |                           42 |
| fine-tuned YOLO11n             |   0.9  | contrast    |       1     |    0.272 | 0.427 |                       2.2  |                            0 |

### Tracking (ground-truth tracks, 25–55 s)

| detector           | tracker         |   detector_fps |   idf1 |   mota |   num_switches |   num_misses |   num_false_positives |   mostly_tracked |
|:-------------------|:----------------|---------------:|-------:|-------:|---------------:|-------------:|----------------------:|-----------------:|
| pretrained YOLO11n | botsort default |           15.2 |  0.69  |  0.638 |             16 |          772 |                   326 |               12 |
| pretrained YOLO11n | botsort tuned   |           15.2 |  0.69  |  0.563 |              4 |         1318 |                    23 |                3 |
| fine-tuned YOLO11n | botsort default |           15   |  0.682 |  0.464 |             13 |          604 |                  1034 |               12 |
| fine-tuned YOLO11n | botsort tuned   |           15   |  0.763 |  0.611 |              5 |          945 |                   250 |                7 |

Chosen tracker: **botsort**, track_buffer = 60, match_thresh = 0.7, new_track_thresh = 0.6 (best IDF1 over a grid of 48 settings, see `results/tracking_tuning.csv`).

### The measure: every method against the count by hand (main clip)

| method                                            | true   |   pred L->R |   pred R->L |   abs error |   % error |   crossings right |   missed |   false |   abs error 37–55 s |   seconds for the clip (CPU) |   cost USD | notes                       |
|:--------------------------------------------------|:-------|------------:|------------:|------------:|----------:|------------------:|---------:|--------:|--------------------:|-----------------------------:|-----------:|:----------------------------|
| classical: MOG2 + contours + centroid tracker     | 7 / 8  |           7 |           2 |           6 |      40   |                 5 |       10 |       4 |                   6 |                         23.2 |     0      |                             |
| pretrained YOLO11n + botsort (default)            | 7 / 8  |           9 |           7 |           3 |      20   |                12 |        3 |       4 |                   2 |                        123.1 |     0      |                             |
| pretrained YOLO11n + botsort (tuned)              | 7 / 8  |           7 |           6 |           2 |      13.3 |                13 |        2 |       0 |                   1 |                        123   |     0      |                             |
| fine-tuned YOLO11n + botsort (default)            | 7 / 8  |           8 |           7 |           2 |      13.3 |                14 |        1 |       1 |                   2 |                        123.4 |     0      |                             |
| fine-tuned YOLO11n + botsort (tuned)              | 7 / 8  |           8 |           7 |           2 |      13.3 |                14 |        1 |       1 |                   2 |                        123.6 |     0      |                             |
| LLM gemini-4-hydrogen (56 frames, 1 every 1.0 s)  | 7 / 8  |           6 |           9 |           2 |      13.3 |                13 |        2 |       2 |                   3 |                         51   |     0.0905 | 62040 tokens in, 9774 out   |
| LLM gemini-4-hydrogen (111 frames, 1 every 0.5 s) | 7 / 8  |           6 |          10 |           3 |      20   |                13 |        2 |       3 |                   3 |                         98.1 |     0.1728 | 122651 tokens in, 17964 out |

### The hard clip (everything unchanged)

| method                               | true   |   pred L->R |   pred R->L |   abs error |   % error |   crossings right |   missed |   false |   seconds for the clip (CPU) |   cost USD | notes   |
|:-------------------------------------|:-------|------------:|------------:|------------:|----------:|------------------:|---------:|--------:|-----------------------------:|-----------:|:--------|
| classical: MOG2 + contours           | 1 / 4  |           1 |           4 |           0 |         0 |                 4 |        1 |       1 |                         27.9 |          0 |         |
| pretrained YOLO11n + botsort (tuned) | 1 / 4  |           4 |           4 |           3 |        60 |                 5 |        0 |       3 |                        144.1 |          0 |         |
| fine-tuned YOLO11n + botsort (tuned) | 1 / 4  |           4 |           4 |           3 |        60 |                 5 |        0 |       3 |                        138.6 |          0 |         |

### Key findings

1. **The final pipeline (fine-tuned YOLO11n + tuned BoT-SORT) gets 14 of the 15 crossings right** on the main clip
   (1 missed, 1 false). The classical baseline gets 5.
2. **A lower mAP can still give a better count.** On the 50 test frames the pretrained model has the higher
   mAP, but the fine-tuned pipeline counts better and keeps identities better (best IDF1). mAP scores single
   frames; the count depends on each car keeping one ID while it crosses the line.
3. **Why the fine-tuned model loses mAP:** it boxes the bus, scooters and pedestrians as cars. None of them
   appear in the training minutes (0–33 s), so a one-class model never learned "not a car". The time split
   reveals this shift; a random split would have hidden it.
4. **Totals hide errors.** A missed car and a false car in the same direction cancel out. On the hard clip the
   classical baseline has a "perfect" total with 1 missed and 1 false crossing. The missed / false columns are
   the honest view.
5. **Hard clip:** every real crossing is found; all false crossings are 0.6 s tracks caused by a motorbike in
   motion blur and a cyclist detected as a car.
6. **The multimodal LLM (Gemini 4 Hydrogen) is a strong baseline:** at 1 frame/s it gets 13 of 15 crossings right
   (2 missed, 2 false) with no training, in 51 s, for about $0.09 per clip (list-price estimate; free on our tier).
   At 2 frames/s it is worse (3 false) and costs twice as much: more frames do not help it follow cars. Its answer
   cannot be checked frame by frame like a track, and it depends on the model version and the prompt. The hard-clip
   call could not run (the model was overloaded, HTTP 503).

## 5. Error analysis

| error   |   time_s | direction   | stage                      |   det_recall_on_car |   pred_ids_on_car |   gt_cars_under_track |
|:--------|---------:|:------------|:---------------------------|--------------------:|------------------:|----------------------:|
| missed  |     39.2 | R->L        | measure                    |                0.89 |                 1 |                       |
| false   |     42.6 | L->R        | detection (false positive) |                     |                   |                     0 |

Figures: `results/figures/01_classical_failures.png`, `03_detector_examples.png`, `06_error_frames.png`,
`06_hard_clip_frames.png`.

## 6. Limits

- **Small numbers:** 15 crossings on the main clip and 5 on the hard clip. One error is 7 % or 20 %, so the
  count error is noisy. The per-crossing table explains each error, which tells you more.
- **One evening, one place, one angle.** The fine-tuned detector is specialised to this view. Daylight clips were
  filmed the next morning, but at other streets, not at this roundabout, so they could not serve as the "same scene,
  other conditions" clip; the hard clip (other angle, moving camera, blur) plays that role.
- **The line is in image coordinates.** If the camera moves, the line moves over the road (the main cause of the
  hard-clip drop). A stabilised video or a line in road coordinates (homography) would fix this.
- **Pre-labels from YOLO11x** may bias the ground truth toward what a YOLO sees. We reviewed every frame and
  report how many boxes changed (`correction_stats.json`). The class-agnostic NMS matters here: without it a van
  got both a "car" and a "truck" box.
- **The detector saw frames from 0–33 s.** The count on the full clip is therefore optimistic. The 37–55 s
  column and the hard clip are the fair tests.
- **The LLM baseline** depends on the model version and the prompt, and it only sees one frame per second.

## 7. How we used generative AI

We used a generative AI assistant as a coding and writing aid: it helped write the notebook code and the helper
functions in `src/` (line counter, MOT files, cached tracking, ground-truth tools, live run, LLM runner), proposed
first versions of the box and track corrections, and drafted parts of this README.

We filmed the videos, agreed on the question, the counting line, the split and the settings, and aligned the
methods with the course slides and exercises. We verified all the ground truth ourselves: the corrected boxes on
every review sheet, the tracks on the review video (where we found and fixed three errors), and every crossing on
the count cards. We ran the pipeline and the LLM baseline on our own laptop and checked the results by looking at
the frames.

## 8. How to run

```bash
pip install -r requirements.txt
# put main.mp4 and hard.mp4 in data/videos/
# (optional) set GEMINI_API_KEY for the LLM baseline; answers are cached in results/
jupyter notebook notebooks/   # run 01 → 06 in order
python -m src.run             # live run
```
