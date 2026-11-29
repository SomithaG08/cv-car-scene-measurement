# The true count

`hand_count.csv` (main clip, 15 crossings) and `hand_count_hard.csv` (hard clip, 5 crossings): one row per car that
crosses the yellow counting line.

**Rule:** a car counts if it appears on one side of the line and leaves on the other side. The direction is from the
side it came from to the side it left by. A car that crosses and comes back is not counted. Motorbikes, bikes and
buses are not counted.

**How it was made:**
1. Every moment where *any* source sees a crossing (first count, classical, pretrained and fine-tuned pipelines) is a
   candidate: `candidates.csv` (28 candidates).
2. Each candidate is drawn as a card: 3 zoomed frames (1 s before, at, 1 s after) with the line
   (`python -m src.count_cards` → `data/review/cards_main.jpg`, `cards_hard.jpg`).
3. Each card was checked frame by frame and the decision written in `candidates.csv` (with the reason for every "no").
   The count was made with the help of an AI assistant and confirmed by the group on the cards.
4. Cross-check: for 25–55 s, the independent track ground truth (`annotations/tracking/gt.txt`) gives exactly the
   same 10 crossings.
