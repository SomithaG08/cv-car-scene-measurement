"""Multimodal LLM baseline: send frames of the clip to Gemini and ask the same question.

Frames are sampled at a fixed rate, the counting line and the time are drawn on each frame, and all frames go
in ONE request with the counting rule. The answer, token usage, time and cost are saved to results/ so the
notebook can be re-run (and graded) without calling the API again.

Needs:  pip install google-genai   and an API key from https://aistudio.google.com  in the environment
variable GEMINI_API_KEY (never write the key in a notebook or in Git).
"""
from __future__ import annotations

import json
import os
import time

import cv2

from . import config as C
from . import utils as U

# Check the model name and the price on https://ai.google.dev/gemini-api/docs/pricing before running.
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.7-flash")   # change with: set GEMINI_MODEL=...
PRICE_IN_PER_M = 0.75     # USD per 1M input tokens (paid tier list price)
PRICE_OUT_PER_M = 4.50    # USD per 1M output tokens (paid tier list price, includes thinking tokens)

PROMPT = """You are given {n} frames from a fixed street camera at a roundabout, taken every {step:.2f} seconds
(the time is written in red at the top left of each frame). A vertical yellow line is drawn on the road.

Question: how many CARS cross the yellow line in each direction during the clip?
Rules:
- "car" = passenger car, SUV or van. Do not count motorbikes, bicycles, buses or people.
- A car counts if it is first seen on one side of the line and last seen on the other side.
  A car that crosses and comes back is not counted. Count each car at most once.
- "L->R" = from the left side of the line to the right side. "R->L" = from right to left.

Answer ONLY with JSON of this form:
{{"L->R": <int>, "R->L": <int>, "crossings": [{{"time_s": <float>, "direction": "L->R" or "R->L", "description": "<short>"}}]}}
"""


def sample_frames(video, every_s=1.0, max_side=768):
    info = U.video_info(video)
    step = max(1, round(every_s * info["fps"]))
    out = []
    for i, f in U.iter_frames(video, step=step):
        U.draw_line(f)
        cv2.putText(f, f"t={i / info['fps']:.1f}s", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        s = max_side / max(f.shape[:2])
        f = cv2.resize(f, None, fx=s, fy=s) if s < 1 else f
        out.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    return out, step / info["fps"]


def ask_gemini(video, every_s=1.0, cache_name=None, model=MODEL, force=False):
    """Return a dict with the counts, tokens, seconds and cost. Uses results/<cache_name>.json if it exists."""
    cache = C.RESULTS / f"{cache_name}.json" if cache_name else None
    if cache and cache.exists() and not force:
        return json.loads(cache.read_text())
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("Set the GEMINI_API_KEY environment variable first (key from aistudio.google.com).")

    from google import genai
    from google.genai import types

    jpgs, step = sample_frames(video, every_s)
    client = genai.Client()
    parts = [PROMPT.format(n=len(jpgs), step=step)] + [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in jpgs]
    t0 = time.time()
    resp = client.models.generate_content(
        model=model, contents=parts,
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"))
    secs = time.time() - t0
    u = resp.usage_metadata
    tok_in = u.prompt_token_count or 0
    tok_out = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    answer = json.loads(resp.text)
    out = dict(model=model, frames=len(jpgs), every_s=round(step, 2), seconds=round(secs, 1),
               tokens_in=tok_in, tokens_out=tok_out,
               cost_usd=round(tok_in / 1e6 * PRICE_IN_PER_M + tok_out / 1e6 * PRICE_OUT_PER_M, 4),
               **{d: int(answer.get(d, 0)) for d in C.DIRECTIONS}, crossings=answer.get("crossings", []))
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out, indent=2))
    return out
