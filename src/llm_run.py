"""Run only the multimodal LLM baseline and save the answers in results/ (used by notebooks 05 and 06).

    set GEMINI_API_KEY=your_key        (Windows cmd)   or   export GEMINI_API_KEY=your_key
    python -m src.llm_run
"""
from . import config as C
from . import llm_baseline as L


def main():
    try:
        _run()
    except Exception as e:
        print("LLM call failed:", e)
        if "503" in str(e) or "UNAVAILABLE" in str(e):
            print("The model is busy right now (temporary). Wait a minute and run the same command again:"
                  " finished calls are kept and not repeated.")
            return
        try:
            from google import genai
            names = [m.name.split("/")[-1] for m in genai.Client().models.list() if "flash" in m.name]
            print("Models with 'flash' available on your key:", names)
            print("Pick one, e.g.  set GEMINI_MODEL=" + (names[0] if names else "<name>") + "  and run again.")
        except Exception:
            pass


def _run():
    for video, every, name in [(C.MAIN_CLIP, 1.0, "llm_main_1.0s"), (C.MAIN_CLIP, 0.5, "llm_main_0.5s"),
                               (C.HARD_CLIP, 1.0, "llm_hard_1.0s")]:
        r = L.ask_gemini(video, every_s=every, cache_name=name)   # reuses results/<name>.json if it exists
        print(f"{name}: L->R {r['L->R']}  R->L {r['R->L']}  | {r['frames']} frames, {r['seconds']} s, "
              f"{r['tokens_in']} tokens in, ${r['cost_usd']}")
    print("Answers saved in results/llm_*.json")


if __name__ == "__main__":
    main()
