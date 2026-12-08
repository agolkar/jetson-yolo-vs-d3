"""One D3 measurement in a fresh process:  python src/d3_runner.py <job.json> <result.json>

The model runs in this process through its own package code (d3_runtime.D3, the same path as its d3_server.py),
so no HTTP or JSON overhead is measured. kinds: speed (settings of image size, question count, questions per pass),
accuracy (presence and people-count questions on a dataset), replay (the desk clip in real time, the dashboard's
questions), coldstart (process start to first answer). The fast kernels are on when /opt/fla is on PYTHONPATH.
"""
import os
import sys
import time

T_PROC = None
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common  # noqa: E402

    T_PROC = common.process_start_monotonic()
os.environ.setdefault("D3_FUSED", "0")              # the fused path is for AMD GPUs
os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")

import json  # noqa: E402
import mmap  # noqa: E402
import random  # noqa: E402
from bisect import bisect_right  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import common  # noqa: E402,F811
from common import CFG, CLASSES, COUNTS  # noqa: E402

T_IMPORTED = time.monotonic()

# 16 yes/no questions for the question-count sweep: the ten object questions, then six more about a desk scene.
POOL = [(f"is_{c}", CFG["classes"][c]["ask"]) for c in CLASSES] + [
    ("looking", "Is someone looking at the camera?"),
    ("holding_phone", "Is someone holding a phone?"),
    ("smiling", "Is anyone smiling?"),
    ("glasses", "Is anyone wearing glasses?"),
    ("indoors", "Is this scene indoors?"),
    ("daylight", "Is the room lit by daylight?"),
]


def yes_no(qs):
    return {k: {"type": "noul", "instructions": text} for k, text in qs}


def dashboard_questions():
    data = common.read_json(os.path.join(common.DEMO_MODELS, "d3_questions.json"))
    out = {}
    for q in data["questions"]:
        spec = {"type": q["type"], "instructions": q["instructions"]}
        if "criteria" in q:
            spec["criteria"] = q["criteria"]
        out[q["id"]] = spec
    return out


def accuracy_questions():
    qs = yes_no([(f"is_{c}", CFG["classes"][c]["ask"]) for c in CLASSES])
    qs["people"] = {"type": "choice", "instructions": CFG["count"]["ask"], "criteria": dict(CFG["count"]["choices"])}
    return qs


def fit(img_bgr, size):
    """Longest side down to `size` (never enlarged), as RGB PIL: what D3 is given."""
    h, w = img_bgr.shape[:2]
    r = min(1.0, size / max(w, h))
    if r < 1.0:
        img_bgr = cv2.resize(img_bgr, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def summary(ms):
    a = np.asarray(ms, float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p5": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


class Model:
    def __init__(self, name, batch_size):
        self.dir = common.d3_dir(name)
        sys.path.insert(0, self.dir)
        from d3_runtime import D3, kernel_report  # the package's own code (reviewed; see prepare.py d3)

        self.d3 = D3.from_pretrained(self.dir, device="cuda:0", batch_size=batch_size, verify="fast")
        self.kernels = kernel_report()

    def ask(self, pil, questions, state="A frame from a live webcam."):
        """One request; returns (answers, tokens, prepare_ms, run_ms)."""
        t0 = time.perf_counter()
        images = self.d3.load_images([pil])
        prepared = self.d3.prepare(state, questions, images, None)
        t1 = time.perf_counter()
        probs, tokens = self.d3.run(prepared)
        self.d3.synchronize()
        t2 = time.perf_counter()
        answers = self.d3.respond(prepared, probs, tokens)["answers"]
        return answers, tokens, (t1 - t0) * 1000, (t2 - t1) * 1000


def bench_frames(n=16):
    meta, clip = common.webcam_clip()
    out = []
    if meta:
        with open(clip, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            for i in np.linspace(0, meta["frames"] - 1, n).astype(int):
                o, s = meta["offsets"][i], meta["sizes"][i]
                out.append(cv2.imdecode(np.frombuffer(mm[o:o + s], np.uint8), cv2.IMREAD_COLOR))
        return out, "desk clip, 1280x720"
    for item in common.dataset("coco")["items"][:n]:
        out.append(cv2.imread(item["path"]))
    return out, "COCO images"


def run_speed(m, job):
    frames, source = bench_frames()
    warm, meas = job.get("rounds", [CFG["d3"]["warmup_rounds"], CFG["d3"]["measure_rounds"]])
    settings = list(job["settings"])
    random.Random(job.get("seed", 0)).shuffle(settings)
    results, windows = {}, {}
    for st in settings:
        qs = dashboard_questions() if st["questions"] == "dashboard" else yes_no(POOL[: st["questions"]])
        prep, run, total, toks = [], [], [], []
        for r in range(warm + meas):
            if r == warm:
                t_w0 = time.monotonic()
            t0 = time.perf_counter()
            pil = fit(frames[r % len(frames)], st["size"])
            _, tokens, p_ms, r_ms = m.ask(pil, qs)
            t1 = time.perf_counter()
            if r >= warm:
                prep.append(p_ms)
                run.append(r_ms)
                total.append((t1 - t0) * 1000)
                toks.append(tokens)
        key = st["key"]
        windows[key] = [t_w0, time.monotonic()]
        results[key] = {**st, "n_questions": len(qs), "image": list(pil.size), "tokens": float(np.mean(toks)),
                        "ms": {"prepare": summary(prep), "run": summary(run), "total": summary(total)},
                        "series_ms": [round(x, 2) for x in total]}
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
            a, tokens, p_ms, r_ms = m.ask(pil, qs, state="A photo.")
            ppl = a["people"]
            rows.append({"id": item["id"], "score": {c: round(float(a[f"is_{c}"]["noul"]), 5) for c in CLASSES},
                         "people": ppl.get("choice"), "people_p": {k: round(float(v), 5) for k, v in ppl["probabilities"].items()},
                         "ms": round(p_ms + r_ms, 1), "tokens": tokens})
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
        a, tokens, p_ms, r_ms = m.ask(pil, qs)
        done = time.monotonic() - start
        noul = {k: round(float(v["noul"]), 4) for k, v in a.items() if "noul" in v}
        choice = {k: v.get("choice") for k, v in a.items() if "choice" in v}
        rows.append({"frame": i, "t_capture": round(float(t_rel[i]), 4), "t_done": round(done, 4),
                     "decode_resize_ms": round((t1 - t0) * 1000, 2), "prepare_ms": round(p_ms, 2),
                     "run_ms": round(r_ms, 2), "noul": noul, "choice": choice})
    lat = [(r["t_done"] - r["t_capture"]) * 1000 for r in rows]
    return {"windows": {"measure": [start, start + dur]}, "processed": len(rows), "answers_per_s": len(rows) / dur,
            "latency_ms": summary(lat), "run_ms": summary([r["run_ms"] for r in rows]), "rows": rows,
            "questions": list(qs)}


def sync_start(job):
    if not job.get("go_file"):
        return time.monotonic() + 0.2
    open(job["ready_file"], "w").close()
    while not os.path.exists(job["go_file"]):
        time.sleep(0.02)
    start = float(open(job["go_file"]).read())
    time.sleep(max(0.0, start - time.monotonic()))
    return start


def main(job_path, result_path):
    job = json.load(open(job_path))
    mem0 = common.mem_available_mb()
    t_load0 = time.monotonic()
    m = Model(job["model"], job.get("batch_size", CFG["d3"]["default_batch"]))
    t_loaded = time.monotonic()
    res = {"runner": "d3", "model": job["model"], "kernels": m.kernels, "torch": torch.__version__,
           "batch_size": m.d3.batch_size, "params": m.d3.parameter_count(), "load_s": round(t_loaded - t_load0, 3)}
    if job["kind"] == "coldstart":
        frames, _ = bench_frames(1)
        warm = m.d3.warmup() if job.get("warmup", True) else 0.0
        t_warm = time.monotonic()
        m.ask(fit(frames[0], CFG["d3"]["width"]), dashboard_questions())
        t_first = time.monotonic()
        res.update({"import_s": T_IMPORTED - T_PROC, "load_s": t_loaded - t_load0, "warmup_s": warm,
                    "first_answer_s": t_first - t_warm, "first_result_s": t_first - T_PROC,
                    "windows": {"measure": [T_PROC, t_first]}})
    else:
        m.d3.warmup()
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
