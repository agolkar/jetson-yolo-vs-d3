"""Run the jobs of one block (called by bench.sh, inside the container). Resumable: finished jobs are skipped.

  python src/run.py --run main --block main --power 25W --clocks locked
  python src/run.py --run main --block coldstart --list          (job ids, one per line)
  python src/run.py --run main --block power --modes             (power modes to sweep)

Blocks: main (E1 speed, E3 accuracy on COCO and Open Images), coldstart (E6), power (E7), webcam (E4 replay,
E5 both at once, E3 on your labelled frames). Each job is one fresh runner process (two for "both at once"),
with telemetry sampled around it, after the board has cooled down.
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import prepare  # noqa: E402
from common import CFG  # noqa: E402

SRC = common.SRC
PY = sys.executable


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def smoke_config(cfg):
    """A ten-minute version of everything, to check the pipeline and the report before the long run."""
    cfg = copy.deepcopy(cfg)
    cfg["run"].update(repeats=1, idle_s=5, cool_max_s=20)
    cfg["yolo"].update(models=["yolo26n"], imgsz=[640], batches=[], warmup_frames=20, measure_frames=60)
    cfg["d3"].update(models=["d3-lite"], widths=[640], question_counts=[1, 8], batch_sizes=[4], warmup_rounds=1,
                     measure_rounds=3)
    cfg["accuracy"].update(yolo=[["yolo26n", 640, "fp16"]], d3=[["d3-lite", 640]])
    cfg["webcam"].update(repeats=1)
    cfg["coldstart"].update(yolo=[["yolo26n", 640, "fp16"]], d3=["d3-lite"])
    cfg["power"].update(modes=["25W"], yolo=[["yolo26n", 640, "fp16"]], d3=[["d3-lite", 640]])
    cfg["smoke"] = {"limit": 20, "max_seconds": 20}
    return cfg


# ------------------------------------------------------------------------------------------------ jobs
def d3_sweep(cfg):
    d = cfg["d3"]
    sweep = [{"key": f"q{q}-s{d['width']}", "questions": q, "size": d["width"], "factor": "questions"}
             for q in d["question_counts"]]
    sweep += [{"key": f"dash-s{w}", "questions": "dashboard", "size": w, "factor": "size"} for w in d["widths"]]
    return sweep


def d3_batch(cfg, model):
    return cfg["d3"].get("model_batch", {}).get(model, cfg["d3"]["default_batch"])


def jobs_for(cfg, block, power=None, clocks=None):
    R = range(cfg["run"]["repeats"])
    y, d, acc, cam = cfg["yolo"], cfg["d3"], cfg["accuracy"], cfg["webcam"]
    smoke = cfg.get("smoke", {})
    J = []
    if block == "main":
        for r in R:  # repeats outermost: a slow drift (heat, clocks) spreads over all settings instead of one
            for m in y["models"]:
                for s in y["imgsz"]:
                    for p in y["precision"]:
                        J.append({"id": f"yolo-speed-{m}-{s}-b1-{p}-r{r}", "exp": "speed", "runner": "yolo",
                                  "kind": "speed", "model": m, "imgsz": s, "batch": 1, "precision": p, "repeat": r})
            for b in y["batches"]:
                for p in y["precision"]:
                    m = y["batch_model"]
                    J.append({"id": f"yolo-speed-{m}-640-b{b}-{p}-r{r}", "exp": "speed", "runner": "yolo",
                              "kind": "speed", "model": m, "imgsz": 640, "batch": b, "precision": p, "repeat": r})
            for m in d["models"]:
                J.append({"id": f"d3-speed-{m}-fla-r{r}", "exp": "speed", "runner": "d3", "kind": "speed",
                          "model": m, "kernels": "fla", "batch_size": d3_batch(cfg, m), "settings": d3_sweep(cfg),
                          "repeat": r, "seed": r})
            for b in d["batch_sizes"]:
                if b != d["default_batch"]:
                    J.append({"id": f"d3-speed-{d['batch_model']}-fla-bs{b}-r{r}", "exp": "speed", "runner": "d3",
                              "kind": "speed", "model": d["batch_model"], "kernels": "fla", "batch_size": b,
                              "settings": [{"key": f"q8-s{d['width']}", "questions": 8, "size": d["width"],
                                            "factor": "batch"}], "repeat": r, "seed": r})
            torch_settings = [s for s in d3_sweep(cfg) if s["key"] in (f"q1-s{d['width']}", f"q8-s{d['width']}",
                                                                       f"dash-s{d['width']}")]
            J.append({"id": f"d3-speed-{d['kernel_model']}-torch-r{r}", "exp": "speed", "runner": "d3", "kind": "speed",
                      "model": d["kernel_model"], "kernels": "torch", "batch_size": d["default_batch"],
                      "settings": torch_settings, "repeat": r, "seed": r})
        for m, s, p in acc["yolo"]:
            J.append({"id": f"yolo-acc-{m}-{s}-{p}", "exp": "accuracy", "runner": "yolo", "kind": "accuracy",
                      "model": m, "imgsz": s, "batch": 1, "precision": p, "datasets": ["coco", "openimages"],
                      "needs": ["coco", "openimages"]})
        for m, s in acc["d3"]:
            J.append({"id": f"d3-acc-{m}-{s}", "exp": "accuracy", "runner": "d3", "kind": "accuracy", "model": m,
                      "kernels": "fla", "size": s, "datasets": ["coco", "openimages"], "needs": ["coco", "openimages"]})
    elif block == "webcam":
        for m, s, p in acc["yolo"]:
            J.append({"id": f"yolo-acc-webcam-{m}-{s}-{p}", "exp": "accuracy", "runner": "yolo", "kind": "accuracy",
                      "model": m, "imgsz": s, "batch": 1, "precision": p, "datasets": ["webcam"], "needs": ["labels"]})
        for m, s in acc["d3"]:
            J.append({"id": f"d3-acc-webcam-{m}-{s}", "exp": "accuracy", "runner": "d3", "kind": "accuracy",
                      "model": m, "kernels": "fla", "size": s, "datasets": ["webcam"], "needs": ["labels"]})
        ym, ys, yp = cam["yolo"]
        dm, ds = cam["d3"]
        for r in range(cam["repeats"]):
            yj = {"runner": "yolo", "kind": "replay", "model": ym, "imgsz": ys, "batch": 1, "precision": yp}
            dj = {"runner": "d3", "kind": "replay", "model": dm, "kernels": "fla", "size": ds}
            J.append({"id": f"replay-yolo-r{r}", "exp": "replay", **yj, "repeat": r, "needs": ["clip"]})
            J.append({"id": f"replay-d3-r{r}", "exp": "replay", **dj, "repeat": r, "needs": ["clip"]})
            J.append({"id": f"replay-both-r{r}", "exp": "hybrid", "runner": "both", "parts": {"yolo": yj, "d3": dj},
                      "repeat": r, "needs": ["clip"]})
    elif block == "coldstart":
        variants = [("files-cold", {}), ("files-warm", {})]
        for r in range(2 if not smoke else 1):
            for m, s, p in cfg["coldstart"]["yolo"]:
                for v, extra in variants:
                    J.append({"id": f"cold-yolo-{m}-{s}-{p}-{v}-r{r}", "exp": "coldstart", "runner": "yolo",
                              "kind": "coldstart", "model": m, "imgsz": s, "batch": 1, "precision": p, "variant": v,
                              "repeat": r})
            for m in cfg["coldstart"]["d3"]:
                for v, extra in variants + ([("triton-cold", {"fresh_triton": True})] if r == 0 else []):
                    J.append({"id": f"cold-d3-{m}-{v}-r{r}", "exp": "coldstart", "runner": "d3", "kind": "coldstart",
                              "model": m, "kernels": "fla", "variant": v, "repeat": r, **extra})
    elif block == "power":
        pw = cfg["power"]
        for r in R:
            for m, s, p in pw["yolo"]:
                J.append({"id": f"power-{power}-{clocks}-yolo-{m}-{s}-{p}-r{r}", "exp": "power", "runner": "yolo",
                          "kind": "speed", "model": m, "imgsz": s, "batch": 1, "precision": p, "repeat": r})
            for m, s in pw["d3"]:
                J.append({"id": f"power-{power}-{clocks}-d3-{m}-{s}-r{r}", "exp": "power", "runner": "d3",
                          "kind": "speed", "model": m, "kernels": "fla", "batch_size": d["default_batch"],
                          "settings": [{"key": f"dash-s{s}", "questions": "dashboard", "size": s, "factor": "power"}],
                          "repeat": r, "seed": r})
    for j in J:
        if j["runner"] == "d3" and "batch_size" not in j:
            j["batch_size"] = d3_batch(cfg, j["model"])
        if smoke:
            j.setdefault("limit", smoke["limit"])
            j.setdefault("max_seconds", smoke["max_seconds"])
            j["frames_n"] = [cfg["yolo"]["warmup_frames"], cfg["yolo"]["measure_frames"]]
            j["rounds"] = [cfg["d3"]["warmup_rounds"], cfg["d3"]["measure_rounds"]]
            for part in j.get("parts", {}).values():
                part["max_seconds"] = smoke["max_seconds"]
    return J


def missing(job):
    for need in job.get("needs", []):
        if need in ("coco", "openimages") and common.dataset(need) is None:
            return f"dataset {need} not prepared"
        if need == "clip" and common.webcam_clip()[0] is None:
            return "no desk clip recorded (studio, step 1)"
        if need == "labels" and prepare.webcam(quiet=True) == 0:
            return "no labelled frames yet (studio, step 2)"
    return None


# ------------------------------------------------------------------------------------------------ running
def cool_down(cfg):
    t0 = time.monotonic()
    while time.monotonic() - t0 < cfg["run"]["cool_max_s"]:
        t = common.temp_max_now()
        if t is None or t < cfg["run"]["cool_below_c"]:
            break
        time.sleep(2)
    return round(time.monotonic() - t0, 1), common.temp_max_now()


def env_for(part, tmp):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if part.get("kernels") == "fla":
        env["PYTHONPATH"] = "/opt/fla"
    if part.get("fresh_triton"):
        fresh = os.path.join(tmp, "triton-fresh")
        shutil.rmtree(fresh, ignore_errors=True)
        os.makedirs(fresh)
        env["TRITON_CACHE_DIR"] = fresh
    return env


def spawn(part, tmp, name, extra=None):
    spec = {**part, **(extra or {})}
    jp, rp = os.path.join(tmp, f"{name}.job.json"), os.path.join(tmp, f"{name}.result.json")
    for p in (rp,):
        if os.path.exists(p):
            os.remove(p)
    common.atomic_json(jp, spec)
    script = os.path.join(SRC, "yolo_runner.py" if part["runner"] == "yolo" else "d3_runner.py")
    errf = open(os.path.join(tmp, f"{name}.stderr"), "w")
    proc = subprocess.Popen([PY, script, jp, rp], env=env_for(part, tmp), stdout=errf, stderr=subprocess.STDOUT)
    return proc, rp, errf


def finish(proc, rp, errf, timeout):
    try:
        code = proc.wait(timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "timeout"
    errf.close()
    if code == 0 and os.path.exists(rp):
        return common.read_json(rp), None
    tail = open(errf.name, errors="replace").read()[-3000:]
    return None, f"exit {code}: {tail}"


def run_job(job, cfg, paths, block_info):
    tmp = paths["tmp"]
    cool_s, temp0 = cool_down(cfg)
    sampler = common.Sampler(os.path.join(paths["telemetry"], f"{job['id']}.csv"), cfg["run"]["sample_hz"])
    t0 = time.monotonic()
    timeout = 4 * 3600 if job["exp"] == "accuracy" else 3600
    error = None
    try:
        if job["runner"] == "both":
            ready = {k: os.path.join(tmp, f"{k}.ready") for k in job["parts"]}
            go = os.path.join(tmp, "go")
            for p in list(ready.values()) + [go]:
                if os.path.exists(p):
                    os.remove(p)
            procs = {k: spawn(part, tmp, k, {"ready_file": ready[k], "go_file": go}) for k, part in job["parts"].items()}
            deadline = time.monotonic() + 900
            while not all(os.path.exists(p) for p in ready.values()):
                if time.monotonic() > deadline or any(pr[0].poll() is not None for pr in procs.values()):
                    break
                time.sleep(0.2)
            with open(go + ".tmp", "w") as f:
                f.write(str(time.monotonic() + 1.0))
            os.replace(go + ".tmp", go)
            raw, errs = {}, []
            for k, pr in procs.items():
                raw[k], e = finish(*pr, timeout)
                if e:
                    errs.append(f"{k}: {e}")
            error = "; ".join(errs) or None
        else:
            raw, error = finish(*spawn(job, tmp, "job"), timeout)
    finally:
        samples = sampler.stop()
    t1 = time.monotonic()
    res = {"job": job, "block": block_info, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "seconds": round(t1 - t0, 1), "cooldown_s": cool_s, "temp_start_c": temp0}
    if error:
        res["failed"] = error
        log(f"  FAILED {job['id']}: {error.strip().splitlines()[-1] if error.strip() else error}")
    else:
        res["raw"] = raw
        idle = block_info.get("idle_w")
        windows = {}
        parts = raw.items() if job["runner"] == "both" else [("", raw)]
        for prefix, r in parts:
            for name, (a, b) in (r.get("windows") or {}).items():
                windows[f"{prefix}:{name}" if prefix else name] = [a, b]
        res["telemetry"] = {k: common.window_stats(samples, a, b, idle) for k, (a, b) in windows.items()}
        main = windows.get("measure") or windows.get("yolo:measure") or next(iter(windows.values()), None)
        if main:
            res["trace"] = common.trace(samples, main[0] - 2, main[1] + 2, 0.25 if main[1] - main[0] < 400 else 2.0)
            res["trace_t0"] = 2.0
    common.atomic_json(os.path.join(paths["jobs"], f"{job['id']}.json"), res)
    return res


def measure_idle(cfg, paths, key):
    cool_down(cfg)
    s = common.Sampler(os.path.join(paths["telemetry"], f"idle-{key}.csv"), cfg["run"]["sample_hz"])
    t0 = time.monotonic()
    time.sleep(cfg["run"]["idle_s"])
    t1 = time.monotonic()
    st = common.window_stats(s.stop(), t0, t1)
    return st


def environment():
    import platform

    import re

    l4t = os.environ.get("L4T", "")
    m = re.match(r"R(\d+) \(release\), REVISION: ([\d.]+)", l4t)
    info = {"kernel": platform.release(), "python": platform.python_version(),
            "l4t": f"L4T R{m.group(1)}.{m.group(2)}" if m else l4t, "board": os.environ.get("BOARD", ""),
            "mem_total_mb": None}
    with open("/proc/meminfo") as m:
        info["mem_total_mb"] = int(m.readline().split()[1]) // 1024
    # Versions from package metadata: importing torch here would keep it in memory during every job.
    from importlib import metadata

    for key, names, path in [("numpy", ["numpy"], None), ("opencv", ["opencv-python-headless"], None),
                             ("torch", ["torch"], None), ("tensorrt", ["tensorrt-cu13", "tensorrt"], None),
                             ("transformers", ["transformers"], None), ("triton", ["triton"], None),
                             ("ultralytics", ["ultralytics"], None), ("fla", ["flash-linear-attention"], ["/opt/fla"])]:
        info[key] = "unavailable"
        for name in names:
            found = metadata.distributions(name=name, path=path) if path else metadata.distributions(name=name)
            dist = next(iter(found), None)
            if dist is not None:
                info[key] = dist.version
                break
    clip, _ = common.webcam_clip()
    if clip:
        info["camera"] = {k: clip[k] for k in ("camera", "width", "height", "fps", "duration_s", "frames")}
    info["models"] = common.read_json(os.path.join(common.CACHE, "models", "d3-code.json"), {})
    info["engines"] = common.read_json(common.yolo_dir("engines", "build.json"), {})
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--block", required=True, choices=["main", "webcam", "coldstart", "power"])
    ap.add_argument("--power", default="25W")
    ap.add_argument("--clocks", default="locked")
    ap.add_argument("--only")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--modes", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    cfg = smoke_config(CFG) if a.run == "smoke" else CFG
    if a.modes:
        print("\n".join(cfg["power"]["modes"]))
        return
    jobs = jobs_for(cfg, a.block, a.power, a.clocks)
    if a.list:
        print("\n".join(j["id"] for j in jobs))
        return
    if a.only:
        jobs = [j for j in jobs if j["id"] == a.only]
    base = os.path.join(common.RESULTS, a.run)
    paths = {k: os.path.join(base, k) for k in ("jobs", "telemetry", "tmp", "blocks")}
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    shutil.copy(os.path.join(SRC, "bench.toml"), os.path.join(base, "bench.toml"))
    common.atomic_json(os.path.join(base, "config.json"), cfg, indent=1)  # as run (smoke runs are smaller)
    if not os.path.exists(os.path.join(base, "environment.json")):
        common.atomic_json(os.path.join(base, "environment.json"), environment(), indent=1)

    def done(j):
        r = common.read_json(os.path.join(paths["jobs"], f"{j['id']}.json"))
        return r is not None and (not r.get("failed") or not a.retry_failed)

    todo = [j for j in jobs if not done(j)]
    if not todo:
        log(f"block {a.block}: all {len(jobs)} jobs done")
        return
    key = f"{a.block}-{a.power}-{a.clocks}" + (f"-{a.only}" if a.only else "")
    block_file = os.path.join(paths["blocks"], f"{a.block}-{a.power}-{a.clocks}.json")
    info = common.read_json(block_file)
    if info is None or a.block != "coldstart":
        idle = measure_idle(cfg, paths, key)
        info = {"block": a.block, "power_mode": a.power, "clocks": a.clocks, "clocks_seen": common.clocks_snapshot(),
                "idle": idle, "idle_w": idle["power_w"] if idle else None,
                "idle_mem_avail_mb": idle["mem_avail_min_mb"] if idle else None, "at": time.strftime("%F %T")}
        common.atomic_json(block_file, info, indent=1)
    log(f"block {a.block} ({a.power}, clocks {a.clocks}): {len(todo)} of {len(jobs)} jobs to run; "
        f"idle {info['idle_w']} W")
    t_block = time.monotonic()
    for n, job in enumerate(todo, 1):
        why = missing(job)
        if why:
            log(f"  skip {job['id']}: {why}")
            continue
        with open(os.path.join(base, "progress.txt"), "w") as f:
            el = time.monotonic() - t_block
            eta = el / (n - 1) * (len(todo) - n + 1) if n > 1 else None
            f.write(f"block {a.block} ({a.power}, {a.clocks}): job {n} of {len(todo)}: {job['id']}; "
                    f"{el / 60:.0f} min in" + (f", about {eta / 60:.0f} min left in this block\n" if eta else "\n"))
        t = time.monotonic()
        res = run_job(job, cfg, paths, info)
        if not res.get("failed"):
            log(f"  {job['id']}: {time.monotonic() - t:.0f} s")
    with open(os.path.join(base, "progress.txt"), "w") as f:
        f.write(f"block {a.block} ({a.power}, {a.clocks}): finished at {time.strftime('%H:%M')}\n")


if __name__ == "__main__":
    main()
