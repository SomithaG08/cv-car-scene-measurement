"""Fill README.md from README_template.md with the tables in results/ (run after the notebooks).

    python -m src.make_readme
"""
import json

import pandas as pd

from . import config as C


def md(df: pd.DataFrame, index=False) -> str:
    return df.astype(object).fillna("").to_markdown(index=index) if len(df) else "_not run yet_"


def status() -> str:
    """Warn while the results still rest on draft (uncorrected) ground truth."""
    a = C.ANN
    todo = []
    if not (a / "detection" / "labels").exists():
        todo.append("detection boxes not corrected yet (pre-labels used)")
    if not (a / "tracking" / "gt.txt").exists():
        todo.append("tracks not corrected yet (draft tracks used)")
    if not (C.RESULTS / "llm_main_1.0s.json").exists():
        todo.append("multimodal LLM baseline not run yet")
    return ("> **Work in progress:** " + "; ".join(todo) + ". The numbers below will change.\n") if todo else ""


def main():
    r = C.RESULTS
    t = (C.ROOT / "README_template.md").read_text(encoding="utf-8")
    det = pd.read_csv(r / "detection_map.csv", index_col=0)
    det.index.name = "model"
    t = t.replace("{{STATUS}}", status())
    t = t.replace("{{DETECTION}}", md(det, index=True))
    cnt = r / "detection_counting_error.csv"
    t = t.replace("{{COUNTING}}", md(pd.read_csv(cnt)) if cnt.exists() else "_not run yet_")
    trk = pd.read_csv(r / "tracking_scores.csv")
    t = t.replace("{{TRACKING}}", md(trk))
    tune = pd.read_csv(r / "tracking_tuning.csv").iloc[0]
    t = t.replace("{{TRACKER_CHOICE}}", f"**{tune.tracker}**, track_buffer = {int(tune.track_buffer)}, "
                  f"match_thresh = {tune.match_thresh}, new_track_thresh = {tune.new_track_thresh} "
                  f"(best IDF1 over a grid of {len(pd.read_csv(r / 'tracking_tuning.csv'))} settings, "
                  "see `results/tracking_tuning.csv`).")
    t = t.replace("{{RESULTS_MAIN}}", md(pd.read_csv(r / "results_table_main.csv")))
    hard = r / "results_table_hard.csv"
    t = t.replace("{{RESULTS_HARD}}", md(pd.read_csv(hard)) if hard.exists() else "_not run yet_")
    err = r / "error_attribution_main.csv"
    t = t.replace("{{ERRORS}}", md(pd.read_csv(err)) if err.exists() else "_not run yet_")
    (C.ROOT / "README.md").write_text(t, encoding="utf-8")
    print("README.md written")


if __name__ == "__main__":
    main()
