"""Does d1 fit, and how fast is it? One load and a few answers, before any benchmark run:
  ./bench.sh probe-d1            (python src/d1_probe.py [model] in vision-bench:d1)

Prints the free memory before and after each step and the time of each answer. A watchdog stops the process at once
when free memory falls below [run] mem_floor_mb: the CPU and GPU share the 8 GB, and running it out freezes the board.
Nothing is written to results/.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import CFG  # noqa: E402

FLOOR = CFG["run"]["mem_floor_mb"]
low = [common.mem_available_mb()]


def watchdog():
    while True:
        free = common.mem_available_mb()
        low[0] = min(low[0], free)
        if free < FLOOR:
            print(f"\nSTOPPED: free memory fell to {free} MB (floor {FLOOR} MB). d1 does not fit this way.", flush=True)
            os._exit(3)
        time.sleep(0.05)


def say(step, t0=None):
    free = common.mem_available_mb()
    took = f"{time.monotonic() - t0:7.1f} s" if t0 else " " * 9
    print(f"{step:<44} {took}   free {free:5d} MB   lowest so far {low[0]:5d} MB", flush=True)


def brief(v):
    """The headline field of an answer: P(yes), the choice, the level, or how many boxes."""
    for key in ("noul", "choice", "score", "count"):
        if isinstance(v, dict) and key in v:
            return round(v[key], 3) if isinstance(v[key], float) else v[key]
    return v


def main(name):
    threading.Thread(target=watchdog, daemon=True).start()
    print(f"{name}: memory {common.mem_total_mb()} MB in total, floor {FLOOR} MB")
    say("start")
    t0 = time.monotonic()
    import torch  # noqa: F401
    import d1_runner
    say("imports (torch, transformers)", t0)
    t0 = time.monotonic()
    m = d1_runner.Model(name)
    say(f"loaded ({m.params() / 1e9:.2f} B parameters)", t0)
    frames, source = d1_runner.bench_frames(2)
    w = CFG["d1"]["width"]
    asks = [("dashboard's questions", d1_runner.dashboard_questions()),
            ("16 yes/no questions", d1_runner.yes_no(d1_runner.POOL[:16])),
            ("dashboard's questions + boxes", {**d1_runner.dashboard_questions(), "people_boxes": d1_runner.boxes_question()})]
    for label, qs in asks:
        for k in range(3):
            pil = d1_runner.fit(frames[k % len(frames)], w)
            t0 = time.monotonic()
            a, tokens, _, ms = m.ask(pil, qs)
            say(f"{label}, {pil.size[0]}x{pil.size[1]}, #{k + 1} ({tokens} tokens)", t0)
        print("   answers:", {k: brief(v) for k, v in a.items()}, flush=True)
    print(f"PyTorch peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB; lowest free memory {low[0]} MB; frames: {source}")
    print("OK: d1 fits." if low[0] >= 2 * FLOOR else "Fits, but with little room to spare: watch the memory floor in the runs.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else CFG["d1"]["models"][0])
