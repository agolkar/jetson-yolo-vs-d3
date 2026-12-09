"""One d1 measurement in a fresh process:  python src/d1_runner.py <job.json> <result.json>

Liquid AI's d1 runs in this process through its own model code (transformers AutoModel with trust_remote_code, at
the revision bench.toml pins; prepare.py d1 records a hash of every code file), loaded straight onto the GPU in
bfloat16. The same kinds and result shape as d3_runner: speed, accuracy, replay, coldstart. kernels "compile":
model.compile() (torch.compile) before measuring, "eager" without.

d1 reads a frame and all its questions in one pass, inside one call, so its time is not split into preparing and
running the request as D3's is: "prepare" stays empty and "run" is the whole call.
"""
import os
import sys
import time

T_PROC = None
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common  # noqa: E402

    T_PROC = common.process_start_monotonic()
os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")

import json  # noqa: E402
import mmap  # noqa: E402
import random  # noqa: E402
from bisect import bisect_right  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModel  # noqa: E402

import common  # noqa: E402,F811
from common import CFG, CLASSES  # noqa: E402
from d3_runner import POOL, accuracy_questions, bench_frames, dashboard_questions, fit, summary, sync_start, yes_no  # noqa: E402

T_IMPORTED = time.monotonic()


def boxes_question():
    return {"type": "boxes", "instructions": CFG["d1"]["boxes"], "max": CFG["d1"]["boxes_max"]}


def questions_for(st):
    if st["questions"] == "dashboard":
        return dashboard_questions()
    if st["questions"] == "dashboard+boxes":
        return {**dashboard_questions(), "people_boxes": boxes_question()}
    return yes_no(POOL[: st["questions"]])


class Model:
    def __init__(self, name, compiled=False):
        self.dir = common.d1_dir(name)
        # device_map: the weights go from the file straight to the GPU, never a second copy in (shared) memory
        self.m = AutoModel.from_pretrained(self.dir, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda:0")
        self.m.eval()
        if compiled:
            self.m.compile()

    def ask(self, pil, questions, state="A frame from a live webcam."):
        """One request; returns (answers, tokens, prepare_ms (None: not separable), call_ms)."""
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.m.system_one(state, questions, media=[pil])
        torch.cuda.synchronize()
        return out["answers"], out["usage"]["input_tokens"], None, (time.perf_counter() - t0) * 1000

    def warmup(self, rounds=2):
        frames, _ = bench_frames(1)
        t0 = time.monotonic()
        for _ in range(rounds):
            self.ask(fit(frames[0], CFG["d1"]["width"]), dashboard_questions())
        return time.monotonic() - t0

    def params(self):
        return int(sum(p.numel() for p in self.m.parameters()))


def run_speed(m, job):
    frames, source = bench_frames()
    warm, meas = job.get("rounds", [CFG["d1"]["warmup_rounds"], CFG["d1"]["measure_rounds"]])
    settings = list(job["settings"])
    random.Random(job.get("seed", 0)).shuffle(settings)
    results, windows = {}, {}
    for st in settings:
        qs = questions_for(st)
        run, total, toks, found = [], [], [], []
        t_s0 = time.monotonic()
        for r in range(warm + meas):
            if r == warm:
                t_w0 = time.monotonic()
            t0 = time.perf_counter()
            pil = fit(frames[r % len(frames)], st["size"])
            a, tokens, _, r_ms = m.ask(pil, qs)
            t1 = time.perf_counter()
            if r >= warm:
                run.append(r_ms)
                total.append((t1 - t0) * 1000)
                toks.append(tokens)
                if "people_boxes" in a:
                    found.append(a["people_boxes"].get("count", 0))
        key = st["key"]
        windows[key] = [t_w0, time.monotonic()]
        results[key] = {**st, "n_questions": len(qs), "image": list(pil.size), "tokens": float(np.mean(toks)),
                        "warmup_s": round(t_w0 - t_s0, 2),
                        "ms": {"prepare": None, "run": summary(run), "total": summary(total)},
                        "series_ms": [round(x, 2) for x in total]}
        if found:
            results[key]["boxes_median"] = float(np.median(found))
    return {"frames": source, "settings": results, "windows": windows}


def run_accuracy(m, job):
    qs = accuracy_questions()
    out = {}
    t0 = time.monotonic()
    for name in job["datasets"]:
        ds = common.dataset(name)
        if ds is None:
            continue
        rows = []
        for item in ds["items"][: job.get("limit")]:
            pil = fit(cv2.imread(item["path"], cv2.IMREAD_COLOR), job["size"])
            a, tokens, _, r_ms = m.ask(pil, qs, state="A photo.")
            ppl = a["people"]
            rows.append({"id": item["id"], "score": {c: round(float(a[f"is_{c}"]["noul"]), 5) for c in CLASSES},
                         "people": ppl.get("choice"), "people_p": {k: round(float(v), 5) for k, v in ppl["probabilities"].items()},
                         "ms": round(r_ms, 1), "tokens": tokens})
        out[name] = rows
    return {"windows": {"measure": [t0, time.monotonic()]}, "datasets": out, "size": job["size"]}


def run_replay(m, job):
    meta, clip = common.webcam_clip()
    t_rel = np.asarray(meta["t"]) - meta["t"][0]
    f = open(clip, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    qs = dashboard_questions()

    def frame(i):
        o, s = meta["offsets"][i], meta["sizes"][i]
        return cv2.imdecode(np.frombuffer(mm[o:o + s], np.uint8), cv2.IMREAD_COLOR)

    for _ in range(3):
        m.ask(fit(frame(0), job["size"]), qs)
    # Read the whole clip once, into the file cache, before the timed part. Alone, d1 reads a frame from the SSD on
    # demand every 0.4 s, and on this board a read sometimes stalled for up to 30 s (lost NVMe interrupts), which
    # timed the disk rather than d1. With YOLO running too, YOLO's sequential reads keep the cache warm anyway.
    t_pre = time.perf_counter()
    with open(clip, "rb") as g:
        while g.read(16 << 20):
            pass
    preread_s = time.perf_counter() - t_pre
    start = sync_start(job)
    dur = min(float(t_rel[-1]), job.get("max_seconds") or 1e9)
    rows = []
    while True:
        now = time.monotonic() - start
        if now > dur:
            break
        i = max(0, bisect_right(t_rel, now) - 1)
        t0 = time.perf_counter()
        pil = fit(frame(i), job["size"])
        t1 = time.perf_counter()
        a, tokens, _, r_ms = m.ask(pil, qs)
        done = time.monotonic() - start
        noul = {k: round(float(v["noul"]), 4) for k, v in a.items() if "noul" in v}
        choice = {k: v.get("choice") for k, v in a.items() if "choice" in v}
        rows.append({"frame": i, "t_capture": round(float(t_rel[i]), 4), "t_done": round(done, 4),
                     "decode_resize_ms": round((t1 - t0) * 1000, 2), "prepare_ms": None,
                     "run_ms": round(r_ms, 2), "noul": noul, "choice": choice})
    lat = [(r["t_done"] - r["t_capture"]) * 1000 for r in rows]
    return {"windows": {"measure": [start, start + dur]}, "processed": len(rows), "answers_per_s": len(rows) / dur,
            "latency_ms": summary(lat), "run_ms": summary([r["run_ms"] for r in rows]), "rows": rows,
            "questions": list(qs), "clip_preread_s": round(preread_s, 2)}


def main(job_path, result_path):
    job = json.load(open(job_path))
    mem0 = common.mem_available_mb()
    t_load0 = time.monotonic()
    m = Model(job["model"], compiled=job.get("kernels") == "compile")
    t_loaded = time.monotonic()
    res = {"runner": "d1", "model": job["model"], "kernels": job.get("kernels", "eager"), "torch": torch.__version__,
           "transformers": transformers.__version__, "batch_size": None, "params": m.params(),
           "load_s": round(t_loaded - t_load0, 3)}
    if job["kind"] == "coldstart":
        frames, _ = bench_frames(1)
        warm = m.warmup(1) if job.get("warmup", True) else 0.0
        t_warm = time.monotonic()
        m.ask(fit(frames[0], CFG["d1"]["width"]), dashboard_questions())
        t_first = time.monotonic()
        res.update({"import_s": T_IMPORTED - T_PROC, "load_s": t_loaded - t_load0, "warmup_s": warm,
                    "first_answer_s": t_first - t_warm, "first_result_s": t_first - T_PROC,
                    "windows": {"measure": [T_PROC, t_first]}})
    else:
        res["warmup_s"] = round(m.warmup(), 2)   # with kernels "compile", this includes compiling
        torch.cuda.reset_peak_memory_stats()
        res["mem_model_mb"] = mem0 - common.mem_available_mb()
        if job["kind"] == "speed":
            res.update(run_speed(m, job))
        elif job["kind"] == "accuracy":
            res.update(run_accuracy(m, job))
        elif job["kind"] == "replay":
            res.update(run_replay(m, job))
        res["torch_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    common.atomic_json(result_path, res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
