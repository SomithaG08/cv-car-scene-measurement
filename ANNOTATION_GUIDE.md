# Ground truth: how it was made and how we checked it

The boxes and tracks were built in code (notebook `02b_ground_truth`), then **checked by the group**.
Every correction is written in a CSV file, so the notebook can replay it. A ground truth made only by a model
would score other models against that model, so every frame and every track is checked by a person.

## 1 · Detection boxes (200 frames)

The corrected boxes are drawn on `data/review/final_00.jpg` … `final_24.jpg` (8 frames per sheet, boxes numbered;
`boxes_XX.jpg` show the pre-labels before correction).

Rules (written before checking):
- every car gets a box: small, cut by the frame edge, or half hidden behind the Christmas tree
- the box touches the car on all four sides
- vans and SUVs are cars; motorbikes, bikes, buses and people get **no** box
- a far car gets a box when its body is visible, not only its lights
- tiny cars on the streets **behind** the roundabout (around the traffic lights, smaller than about 20 px) get
  **no** box: too small to box reliably, and they never reach the counting line

For each sheet, look at every frame. If something is wrong, add one row to
`annotations/detection/corrections.csv`:

| action | image | box | x1 | y1 | x2 | y2 | note |
|---|---|---|---|---|---|---|---|
| delete | main_00123.jpg | 3 | | | | | box on a scooter |
| add | main_00123.jpg | | 410 | 600 | 470 | 640 | far car missed |
| fix | main_00123.jpg | 1 | 120 | 580 | 260 | 690 | box too loose |

(Pixel coordinates are in the full 576 × 1024 frame; the sheets show y from 470 to 870.)
If you can't measure a box, write the row with only `image` and `note`, and it gets fixed in code.

## 2 · Tracks (25–55 s)

Watch `data/review/tracks_review.mp4` (half speed, every track has a number, frame number at the top).
If something is wrong, add one row to `annotations/tracking/fixes.csv`:

| action | id | other_id | frame | note |
|---|---|---|---|---|
| merge | 12 | 31 | | same car, ID changed behind the van |
| delete | 44 | | | box on a light |
| split | 7 | | 1180 | ID jumps to another car at frame 1180 |
| cut | 9 | | 1400 | box stays after the car left |

## 3 · The true count

Every candidate crossing (from the first count and from every method) is drawn as a card with 3 zoomed frames:
`data/review/cards_main.jpg` and `cards_hard.jpg` (`python -m src.count_cards`). Each card is checked and the
decision written in `annotations/counts/candidates.csv`; the crossings kept are in `hand_count.csv` and
`hand_count_hard.csv`. Details in `annotations/counts/README.md`.

**Rule:** a car counts if it appears on one side of the line and leaves on the other side. Direction = from the
side it came from to the side it left by. A car that crosses and comes back is not counted. Motorbikes, bikes
and buses are not counted.

## 4 · Re-run

Notebooks `02b` → `06` in order, then `python -m src.make_readme`.
