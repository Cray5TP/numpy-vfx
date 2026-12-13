"""Time every transition, three color grades and the kinetic-type modes at 1920x1080.

    python analysis/bench.py        # writes analysis/results.json, prints a table

Median of N timed calls after 3 warm-up calls, one process, default thread settings.
"""
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
from frames import frame_a, frame_b          # noqa: E402
from npvfx import grade, kinetic_type as K, transitions as T   # noqa: E402

W, H, N = 1920, 1080, 30
TRANSITIONS = ["whip", "zoom_through", "spin", "iris", "flood", "wipe", "blur_dissolve", "glitch", "blinds", "leak"]
GRADES = ["food_clean", "teal_orange", "film_2383"]
MODES = ["fade_up", "scatter", "scale_up", "blur_in", "typewriter", "neon", "glitch"]


def ms(fn):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(N):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 1)


def main():
    a, b = frame_a(W, H), frame_b(W, H)
    af = a.astype(np.float32) / 255
    out = {"resolution": f"{W}x{H}", "runs": N, "numpy": np.__version__, "opencv": cv2.__version__,
           "cpu": platform.processor(), "cv2_threads": cv2.getNumThreads(), "transitions": {}, "grades": {}, "kinetic_type": {}}
    for n in TRANSITIONS:
        out["transitions"][n] = ms(lambda: getattr(T, n)(a, b, 0.5))   # p = 0.5, the busiest point of most of them
    for n in GRADES:
        out["grades"][n] = ms(lambda: grade.apply(af, n))
    lines = [K.Line("numpy-vfx", 160, 700)]
    bg = np.zeros((H, W, 3), np.float32)
    for m in MODES:
        out["kinetic_type"][m] = ms(lambda: K.over(bg, K.render_text((H, W), lines, 0.5, mode=m), 160))
    out["max_ms"] = max(max(out[k].values()) for k in ("transitions", "grades", "kinetic_type"))
    out["max_transition_ms"] = max(out["transitions"].values())
    out["median_transition_ms"] = round(statistics.median(out["transitions"].values()), 1)
    (ROOT / "analysis" / "results.json").write_text(json.dumps(out, indent=1))
    for k in ("transitions", "grades", "kinetic_type"):
        for n, v in out[k].items():
            print(f"{k:13s} {n:14s} {v:7.1f} ms")
    print("slowest transition:", out["max_transition_ms"], "ms; slowest of all:", out["max_ms"], "ms")


if __name__ == "__main__":
    main()
