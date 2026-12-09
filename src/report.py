"""Build the HTML report of a run from its raw job results:  python src/report.py --run main

Everything is computed here from results/<run>/jobs/*.json (nothing is typed in by hand) and written into one
self-contained file, out/report-<run>.html, with D3.js inlined: it opens offline. The analysis is also saved as
out/report-<run>.json for anyone who wants the numbers.
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import CFG, CLASSES, COUNTS  # noqa: E402

RNG = np.random.default_rng(7)
YOLO_LABEL = {"yolo26n": "YOLO26n", "yolo26s": "YOLO26s", "yolo26m": "YOLO26m"}
D3_LABEL = {"d3-edge": "d3-edge", "d3-lite": "d3-lite", "d3-nano": "d3-nano"}
D1_LABEL = {"d1-2B": "d1-2B"}
LABEL = {"yolo": YOLO_LABEL, "d3": D3_LABEL, "d1": D1_LABEL}  # by runner (family)
QA = ("d3", "d1")  # the families that answer typed questions


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def rnd(x, n=3):
    if x is None:
        return None
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return round(float(x), n)


# ------------------------------------------------------------------------------------------------ metrics
def average_precision(y, s):
    y, s = np.asarray(y), np.asarray(s)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return None
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / n_pos)


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="mergesort"), kind="mergesort") + 1.0
    # average ranks for ties
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        idx = allv == v
        if idx.sum() > 1:
            ranks[idx] = ranks[idx].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def presence_tables(rows, items, key="gt"):
    """Per class (labels, scores) over the images where the class status is known."""
    truth = {it["id"]: it for it in items}
    out = {}
    for c in CLASSES:
        y, s = [], []
        for r in rows:
            g = truth[r["id"]][key].get(c)
            if g is not None:
                y.append(g)
                s.append(r["score"][c])
        out[c] = (np.array(y, int), np.array(s, float))
    return out


def map_with_ci(tables, reps=1000):
    aps = {c: average_precision(*tables[c]) for c in CLASSES}
    valid = [c for c in CLASSES if aps[c] is not None]
    if not valid:
        return aps, None, None
    point = float(np.mean([aps[c] for c in valid]))
    boots = []
    for _ in range(reps):
        vals = []
        for c in valid:
            y, s = tables[c]
            idx = RNG.integers(0, len(y), len(y))
            ap = average_precision(y[idx], s[idx])
            if ap is not None:
                vals.append(ap)
        if vals:
            boots.append(np.mean(vals))
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (None, None))
    return aps, point, [float(lo), float(hi)] if boots else None


def calibration(tables, bins=10):
    y = np.concatenate([tables[c][0] for c in CLASSES])
    s = np.concatenate([tables[c][1] for c in CLASSES])
    edges = np.linspace(0, 1, bins + 1)
    out, ece = [], 0.0
    for i in range(bins):
        m = (s >= edges[i]) & ((s < edges[i + 1]) if i < bins - 1 else (s <= 1))
        if m.sum():
            out.append({"lo": edges[i], "hi": edges[i + 1], "n": int(m.sum()), "pred": float(s[m].mean()),
                        "obs": float(y[m].mean())})
            ece += m.sum() / len(s) * abs(s[m].mean() - y[m].mean())
    return out, float(ece)


def best_f1(y, s):
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / max(1, y.sum())
    f1 = 2 * prec * rec / np.maximum(1e-9, prec + rec)
    k = int(f1.argmax())
    return float(f1[k]), float(s[order][k])


# ------------------------------------------------------------------------------------------------ loading
OC = {}  # job id -> over-current alarms per second during the job (host/oc-log.sh), where the log covers it


def oc_rates(base, jobs):
    """Over-current alarms (soctherm OC3, which throttles CPU and GPU) per second within each job's time."""
    import bisect

    path = os.path.join(base, "oc-events.log")
    if not os.path.exists(path):
        return {}
    log = [tuple(map(int, line.split())) for line in open(path) if len(line.split()) == 4]
    if len(log) < 2:
        return {}
    ts = [x[0] for x in log]

    def count(t):
        return log[min(bisect.bisect_left(ts, t), len(log) - 1)][3]

    out = {}
    for jid, r in jobs.items():
        end = time.mktime(time.strptime(r["started"], "%Y-%m-%d %H:%M:%S"))  # stamped when the job ended
        start = end - r["seconds"]
        if start >= ts[0] and end <= ts[-1] + 5 and r["seconds"] > 0:
            out[jid] = (count(end) - count(start)) / r["seconds"]
    return out


def oc_of(rs):
    v = [OC[r["job"]["id"]] for r in rs if r["job"]["id"] in OC]
    return rnd(med(v), 1) if v else None


def load(run):
    base = os.path.join(common.RESULTS, run)
    jobs = {}
    for p in glob.glob(os.path.join(base, "jobs", "*.json")):
        r = common.read_json(p)
        if r:
            jobs[r["job"]["id"]] = r
    blocks = {os.path.basename(p)[:-5]: common.read_json(p) for p in glob.glob(os.path.join(base, "blocks", "*.json"))}
    env = common.read_json(os.path.join(base, "environment.json"), {})
    env_d1 = common.read_json(os.path.join(base, "environment-d1.json"), None)
    if env_d1:
        env["d1_image"] = {k: env_d1.get(k) for k in ("python", "torch", "transformers", "triton")}
        env["models"] = {**env.get("models", {}), **{k: v for k, v in env_d1.get("models", {}).items() if k in D1_LABEL}}
    cfg = common.read_json(os.path.join(base, "config.json"), None) or CFG
    fill(cfg, CFG)  # settings added since the run (such as d1's) from bench.toml; the run's own values stay
    return base, jobs, blocks, env, cfg


def fill(a, b):
    for k, v in b.items():
        if k not in a:
            a[k] = v
        elif isinstance(a[k], dict) and isinstance(v, dict):
            fill(a[k], v)


def ok(jobs, exp=None, runner=None):
    for r in jobs.values():
        if r.get("failed"):
            continue
        j = r["job"]
        if exp and j["exp"] != exp:
            continue
        if runner and j["runner"] != runner:
            continue
        yield r


# ------------------------------------------------------------------------------------------------ sections
def yolo_speed(jobs, exp="speed", block_power=None):
    groups = defaultdict(list)
    for r in ok(jobs, exp, "yolo"):
        j = r["job"]
        groups[(j["model"], j["imgsz"], j["batch"], j["precision"], r["block"]["power_mode"], r["block"]["clocks"])].append(r)
    out = []
    for (m, s, b, p, _, _), rs in sorted(groups.items()):
        raw = [r["raw"] for r in rs]
        tel = [r["telemetry"].get("measure") or {} for r in rs]
        per_rep = [x["frame_ms"]["total"]["median"] for x in raw]
        frames = [x["measured_frames"] for x in raw]
        e = [t.get("energy_j") / n if t.get("energy_j") else None for t, n in zip(tel, frames)]
        ea = [t.get("energy_above_idle_j") / n if t.get("energy_above_idle_j") is not None else None
              for t, n in zip(tel, frames)]
        out.append({
            "model": m, "label": YOLO_LABEL.get(m, m), "imgsz": s, "batch": b, "precision": p, "repeats": len(rs),
            "ms": rnd(med(per_rep)), "ms_lo": rnd(min(per_rep)), "ms_hi": rnd(max(per_rep)),
            "p95": rnd(med([x["frame_ms"]["total"]["p95"] for x in raw])),
            "p99": rnd(med([x["frame_ms"]["total"]["p99"] for x in raw])),
            "pre": rnd(med([x["frame_ms"]["pre"]["median"] for x in raw])),
            "infer": rnd(med([x["frame_ms"]["infer"]["median"] for x in raw])),
            "post": rnd(med([x["frame_ms"]["post"]["median"] for x in raw])),
            "fps": rnd(med([x["fps"] for x in raw]), 1),
            "power_w": rnd(med([t.get("power_w") for t in tel])), "energy_j": rnd(med(e), 4),
            "energy_above_idle_j": rnd(med(ea), 4), "gpu_load": rnd(med([t.get("gpu_load") for t in tel]), 1),
            "gpu_mhz": rnd(med([t.get("gpu_mhz") for t in tel]), 0), "temp_c": rnd(max([t.get("temp_max_c") or 0 for t in tel]), 1),
            "mem_mb": rnd(med([x.get("mem_model_mb") for x in raw]), 0), "load_s": rnd(med([x["load_s"] for x in raw])),
            "oc_per_s": oc_of(rs),
            "power_mode": rs[0]["block"]["power_mode"], "clocks": rs[0]["block"]["clocks"],
        })
    return out


def stage(st, part):
    s = st["ms"].get(part)
    return s["median"] if s else None


def d3_speed(jobs, exp="speed", runner="d3"):
    """Time, energy and memory per question setting of the question-answering models (D3, d1: runner)."""
    groups = defaultdict(list)
    for r in ok(jobs, exp, runner):
        j = r["job"]
        for key, st in r["raw"]["settings"].items():
            groups[(j["model"], j["kernels"], j.get("batch_size"), key, r["block"]["power_mode"], r["block"]["clocks"])].append((r, st))
    out = []
    for (m, k, b, key, _, _), pairs in sorted(groups.items()):
        st0 = pairs[0][1]
        per_rep = [st["ms"]["total"]["median"] for _, st in pairs]
        tel = [r["telemetry"].get(key) or {} for r, _ in pairs]
        rounds = [st["ms"]["total"]["n"] for _, st in pairs]
        e = [t["energy_j"] / n if t.get("energy_j") else None for t, n in zip(tel, rounds)]
        ea = [t["energy_above_idle_j"] / n if t.get("energy_above_idle_j") is not None else None for t, n in zip(tel, rounds)]
        nq = st0["n_questions"]
        out.append({
            "model": m, "label": LABEL[runner].get(m, m), "family": runner, "kernels": k, "batch_size": b, "key": key,
            "factor": st0.get("factor"), "questions": st0["questions"], "n_questions": nq, "size": st0["size"],
            "image": st0["image"], "tokens": rnd(med([st["tokens"] for _, st in pairs]), 0), "repeats": len(pairs),
            "ms": rnd(med(per_rep), 1), "ms_lo": rnd(min(per_rep), 1), "ms_hi": rnd(max(per_rep), 1),
            "p95": rnd(med([st["ms"]["total"]["p95"] for _, st in pairs]), 1),
            "prepare": rnd(med([stage(st, "prepare") for _, st in pairs]), 1),
            "run": rnd(med([stage(st, "run") for _, st in pairs]), 1),
            "boxes": rnd(med([st.get("boxes_median") for _, st in pairs]), 1),
            "warmup_s": rnd(med([r["raw"].get("warmup_s") for r, _ in pairs]), 1),
            "power_w": rnd(med([t.get("power_w") for t in tel])), "energy_j": rnd(med(e), 3),
            "energy_above_idle_j": rnd(med(ea), 3), "energy_per_q_j": rnd(med(e) / nq if med(e) else None, 4),
            "gpu_load": rnd(med([t.get("gpu_load") for t in tel]), 1), "temp_c": rnd(max([t.get("temp_max_c") or 0 for t in tel]), 1),
            "mem_mb": rnd(med([r["raw"].get("mem_model_mb") for r, _ in pairs]), 0),
            "torch_peak_mb": rnd(med([r["raw"].get("torch_peak_mb") for r, _ in pairs]), 0),
            "load_s": rnd(med([r["raw"]["load_s"] for r, _ in pairs]), 1),
            "kernel_report": pairs[0][0]["raw"].get("kernels"), "oc_per_s": oc_of([r for r, _ in pairs]),
            "power_mode": pairs[0][0]["block"]["power_mode"], "clocks": pairs[0][0]["block"]["clocks"],
        })
    return out


def same_input(jobs):
    """(config id, dataset) of D3 and d1 runs whose answers equal those at a smaller size of the same model: the images
    were already no larger than the smaller size, and neither enlarges them, so the larger setting saw the same input."""
    runs = defaultdict(dict)
    for runner in QA:
        for r in ok(jobs, "accuracy", runner):
            j = r["job"]
            for ds, rows in r["raw"]["datasets"].items():
                runs[(runner, j["model"], ds)][j["size"]] = {x["id"]: (x["score"], x.get("people")) for x in rows}
    dup = {}
    for (runner, model, ds), by_size in runs.items():
        sizes = sorted(by_size)
        for i, s in enumerate(sizes[1:], 1):
            if by_size[s] == by_size[sizes[i - 1]]:
                dup[(f"{model}-{s}", ds)] = (f"{LABEL[runner][model]} · {s}", f"{LABEL[runner][model]} · {sizes[i - 1]}")
    return dup


def accuracy(jobs):
    configs, per_class, counts, calib = [], [], [], []
    dup = same_input(jobs)
    for r in ok(jobs, "accuracy"):
        j = r["job"]
        if j["runner"] == "yolo":
            cid, label, fam = f"{j['model']}-{j['imgsz']}-{j['precision']}", f"{YOLO_LABEL[j['model']]} · {j['imgsz']}", "yolo"
            model, size = j["model"], j["imgsz"]
        else:
            fam = j["runner"]
            cid, label = f"{j['model']}-{j['size']}", f"{LABEL[fam][j['model']]} · {j['size']}"
            model, size = j["model"], j["size"]
        for dsname, rows in r["raw"]["datasets"].items():
            ds = common.dataset(dsname)
            if ds is None or not rows or (cid, dsname) in dup:
                continue
            items = [it for it in ds["items"] if it["id"] in {x["id"] for x in rows}]
            for variant, key in (("all", "gt"), ("visible", "visible")):
                if variant == "visible" and dsname != "coco":
                    continue
                t = presence_tables(rows, items, key)
                aps, mean_ap, ci = map_with_ci(t)
                aucs = {c: auroc(*t[c]) for c in CLASSES}
                f1s = {c: best_f1(*t[c]) if len(t[c][0]) and t[c][0].sum() else (None, None) for c in CLASSES}
                configs.append({"id": cid, "label": label, "family": fam, "model": model, "size": size,
                                "dataset": dsname, "variant": variant, "map": rnd(mean_ap), "ci": [rnd(x) for x in ci] if ci else None,
                                "mauc": rnd(np.mean([a for a in aucs.values() if a is not None])) if any(aucs.values()) else None,
                                "images": len(rows)})
                for c in CLASSES:
                    y = t[c][0]
                    per_class.append({"id": cid, "dataset": dsname, "variant": variant, "class": c,
                                      "ap": rnd(aps[c]), "auc": rnd(aucs[c]), "f1": rnd(f1s[c][0]),
                                      "threshold": rnd(f1s[c][1]), "pos": int(y.sum()), "neg": int(len(y) - y.sum())})
                if variant == "all":
                    bins, ece = calibration(t)
                    calib.append({"id": cid, "label": label, "family": fam, "model": model, "dataset": dsname,
                                  "bins": bins, "ece": rnd(ece)})
            truth = {it["id"]: it["people"] for it in items}
            pairs = [(truth[x["id"]], x["people"]) for x in rows if truth.get(x["id"]) is not None and x.get("people")]
            if pairs:
                mat = [[sum(1 for t_, p in pairs if t_ == a and p == b) for b in COUNTS] for a in COUNTS]
                counts.append({"id": cid, "label": label, "family": fam, "model": model, "dataset": dsname,
                               "matrix": mat, "accuracy": rnd(sum(1 for t_, p in pairs if t_ == p) / len(pairs)),
                               "within_one": rnd(sum(1 for t_, p in pairs if abs(COUNTS.index(t_) - COUNTS.index(p)) <= 1) / len(pairs)),
                               "n": len(pairs)})
    same = [{"dataset": ds, "label": label, "as": like} for (cid, ds), (label, like) in sorted(dup.items())]
    return {"configs": configs, "per_class": per_class, "counts": counts, "calibration": calib, "same_input": same}


def replay(jobs):
    out = {"solo": {}, "both": {}}
    for r in ok(jobs):
        j = r["job"]
        if j["exp"] == "replay":
            out["solo"].setdefault(j["runner"], []).append(r)
        elif j["exp"] == "hybrid":
            partner = next(k for k in j["parts"] if k != "yolo")   # d3 or d1, running next to YOLO
            out["both"].setdefault(partner, []).append(r)
    res = {}

    def yolo_stats(raw, tel):
        return {"fps": rnd(raw["fps"], 1), "latency_ms": rnd(raw["latency_ms"]["median"], 1),
                "latency_p95": rnd(raw["latency_ms"]["p95"], 1), "infer_ms": rnd(raw["infer_ms"]["median"], 2),
                "decode_ms": rnd(raw["decode_ms"]["median"], 2), "processed": raw["processed"],
                "clip_frames": raw["clip_frames"], "power_w": rnd((tel or {}).get("power_w")),
                "mem_avail_min_mb": (tel or {}).get("mem_avail_min_mb")}

    def d3_stats(raw, tel):
        return {"answers_per_s": rnd(raw["answers_per_s"], 3), "latency_ms": rnd(raw["latency_ms"]["median"], 0),
                "latency_p95": rnd(raw["latency_ms"]["p95"], 0), "run_ms": rnd(raw["run_ms"]["median"], 0),
                "processed": raw["processed"], "power_w": rnd((tel or {}).get("power_w")),
                "mem_avail_min_mb": (tel or {}).get("mem_avail_min_mb")}

    for kind, rs in out["solo"].items():
        stats = [yolo_stats(r["raw"], r["telemetry"].get("measure")) if kind == "yolo" else
                 d3_stats(r["raw"], r["telemetry"].get("measure")) for r in rs]
        res[f"{kind}_alone"] = {k: med([s[k] for s in stats]) for k in stats[0]}
    # Both at once. yolo_both / d3_both: YOLO with D3 (the first pairing); yolo_with_d1 / d1_both: YOLO with d1.
    for partner, runs in out["both"].items():
        bl = [(yolo_stats(r["raw"]["yolo"], r["telemetry"].get("yolo:measure")),
               d3_stats(r["raw"][partner], r["telemetry"].get(f"{partner}:measure"))) for r in runs]
        res["yolo_both" if partner == "d3" else f"yolo_with_{partner}"] = {k: med([b[0][k] for b in bl]) for k in bl[0][0]}
        res[f"{partner}_both"] = {k: med([b[1][k] for b in bl]) for k in bl[0][1]}
    # Timeline of the first solo runs: YOLO person/phone confidence per 0.5 s, D3 and d1 probabilities per answer.
    meta, _ = common.webcam_clip()
    tl = {}
    if out["solo"].get("yolo"):
        rows = np.array(out["solo"]["yolo"][0]["raw"]["rows"], float)
        cols = out["solo"]["yolo"][0]["raw"]["columns"]
        t, pc, ph = rows[:, cols.index("t_capture")], rows[:, cols.index("person_conf")], rows[:, cols.index("phone_conf")]
        step = 0.5
        b = (t // step).astype(int)
        tl["yolo"] = [[round(k * step, 2), round(float(pc[b == k].max()), 3), round(float(ph[b == k].max()), 3)]
                      for k in np.unique(b)]
    for kind in QA:
        if out["solo"].get(kind):
            rows = out["solo"][kind][0]["raw"]["rows"]
            tl[kind] = [[r["t_capture"], r["noul"].get("person"), r["noul"].get("phone"), round(r["t_done"] - r["t_capture"], 3)]
                        for r in rows]
    if meta:
        tl["prompts"] = meta.get("prompts", [])
        tl["duration"] = meta["duration_s"]
    # Agreement: at each D3 (d1) answer, YOLO's verdict on the same frame time (conf > threshold) vs its p >= 0.5.
    for kind in QA:
        if "yolo" not in tl or kind not in tl:
            continue
        yt = np.array(out["solo"]["yolo"][0]["raw"]["rows"], float)
        cols = out["solo"]["yolo"][0]["raw"]["columns"]
        agree = {}
        for name, ci, di in (("person", cols.index("person_conf"), 1), ("phone", cols.index("phone_conf"), 2)):
            hits, n = 0, 0
            for row in tl[kind]:
                if row[di] is None:
                    continue
                k = int(np.abs(yt[:, cols.index("t_capture")] - row[0]).argmin())
                hits += int((yt[k, ci] > 0) == (row[di] >= 0.5))
                n += 1
            agree[name] = rnd(hits / n) if n else None
        res["agreement" if kind == "d3" else f"agreement_{kind}"] = agree
    res["timeline"] = tl
    # Power traces of the solo runs, for the efficiency section
    traces = {}
    for kind, rs in out["solo"].items():
        if rs and rs[0].get("trace"):
            traces[kind] = [[round(x[0] - rs[0]["trace_t0"], 2), x[1]] for x in rs[0]["trace"]]
    res["traces"] = traces
    return res


def coldstart(jobs):
    groups = defaultdict(list)
    for r in ok(jobs, "coldstart"):
        j = r["job"]
        groups[(j["runner"], j["model"], j["variant"])].append(r["raw"])
    out = []
    for (runner, model, variant), raws in sorted(groups.items()):
        # The fastest run, whole (its parts add up to its total): a start reads from disk, and on this board a read
        # sometimes stalls for up to 30 s (lost NVMe interrupts), which only ever adds time. The slowest is kept too.
        best = min(raws, key=lambda x: x["first_result_s"])
        row = {"runner": runner, "model": model, "label": LABEL[runner].get(model, model),
               "variant": variant, "repeats": len(raws), "total_s": rnd(best["first_result_s"], 2),
               "slowest_s": rnd(max(x["first_result_s"] for x in raws), 2),
               "import_s": rnd(best["import_s"], 2), "load_s": rnd(best["load_s"], 2)}
        if runner in QA:
            row["warmup_s"] = rnd(best["warmup_s"], 2)
            row["first_answer_s"] = rnd(best["first_answer_s"], 2)
        else:
            row["first_answer_s"] = rnd(row["total_s"] - row["import_s"] - row["load_s"], 2)
            row["warmup_s"] = 0.0
        out.append(row)
    return out


def failures(jobs):
    return [{"id": r["job"]["id"], "error": (r["failed"].strip().splitlines() or ["?"])[-1][:300]}
            for r in jobs.values() if r.get("failed")]


def joules(j):
    return f"{j * 1000:.0f} mJ" if j < 1 else f"{j:.1f} J"


def findings(d):
    """Plain-language headlines computed from the numbers (no hand-written claims)."""
    out = []
    ys = [x for x in d["yolo_speed"] if x["batch"] == 1 and x["imgsz"] == 640 and x["precision"] == "fp16"]
    dash = [x for x in d["d3_speed"] if x["kernels"] == "fla" and x["questions"] == "dashboard" and x["size"] == 640
            and x["batch_size"] == CFG["d3"]["default_batch"]]
    yn = next((x for x in ys if x["model"] == "yolo26n"), None)
    dl = next((x for x in dash if x["model"] == "d3-lite"), None)
    if yn and dl:
        out.append(f"One YOLO26n frame (640, FP16) takes {yn['ms']:.1f} ms; one d3-lite answer to the dashboard's "
                   f"{dl['n_questions']} questions takes {dl['ms'] / 1000:.2f} s, about {dl['ms'] / yn['ms']:.0f} times longer.")
        if yn.get("energy_j") and dl.get("energy_j"):
            out.append(f"Energy: {joules(yn['energy_j'])} per YOLO26n frame against {joules(dl['energy_j'])} per "
                       f"d3-lite answer round ({joules(dl['energy_per_q_j'])} per question).")
    acc = [c for c in d["accuracy"]["configs"] if c["variant"] == "all" and c["map"] is not None]
    for ds_name, title in (("coco", "COCO"), ("openimages", "Open Images"), ("webcam", "the desk webcam frames")):
        cs = [c for c in acc if c["dataset"] == ds_name]
        by = {f: max((c for c in cs if c["family"] == f), key=lambda c: c["map"], default=None) for f in ("yolo", "d3", "d1")}
        if by["yolo"] and by["d3"]:
            out.append(f"Is each of the ten objects there, on {title} ({by['yolo']['images']} images): mean AP "
                       f"{by['yolo']['map']:.2f} for {by['yolo']['label']}, the best YOLO setting, "
                       + (f"{by['d3']['map']:.2f} for {by['d3']['label']}, the best D3 setting, and "
                          f"{by['d1']['map']:.2f} for {by['d1']['label']}, the best d1 setting." if by["d1"] else
                          f"and {by['d3']['map']:.2f} for {by['d3']['label']}, the best D3 setting."))
    rp = d["replay"]
    if rp.get("yolo_alone") and rp.get("yolo_both"):
        a, b = rp["yolo_alone"], rp["yolo_both"]
        if b["fps"] >= a["fps"] - 0.5:
            first = (f"On the desk clip YOLO26n keeps up with the camera ({b['fps']:.0f} frames/s) while d3-lite runs too; "
                     f"its camera-to-result time goes from {a['latency_ms']:.1f} to {b['latency_ms']:.1f} ms")
        else:
            first = f"With d3-lite running at the same time, YOLO26n on the desk clip drops from {a['fps']:.0f} to {b['fps']:.0f} frames/s"
        out.append(f"{first}; d3-lite answers in {rp['d3_both']['latency_ms'] / 1000:.2f} s instead of "
                   f"{rp['d3_alone']['latency_ms'] / 1000:.2f} s.")
    fp = {x["model"]: x for x in d["yolo_speed"] if x["batch"] == 1 and x["imgsz"] == 640}
    f16 = [x for x in d["yolo_speed"] if x["batch"] == 1 and x["imgsz"] == 640 and x["precision"] == "fp16"]
    f32 = {x["model"]: x for x in d["yolo_speed"] if x["batch"] == 1 and x["imgsz"] == 640 and x["precision"] == "fp32"}
    gains = [f32[x["model"]]["infer"] / x["infer"] for x in f16 if x["model"] in f32 and x["infer"]]
    if gains:
        span = f"{min(gains):.1f}" if f"{min(gains):.1f}" == f"{max(gains):.1f}" else f"{min(gains):.1f} to {max(gains):.1f}"
        out.append(f"FP16 engines run the YOLO network {span} times faster than FP32 at 640.")
    k = {x["kernels"]: x for x in d["d3_speed"] if x["model"] == CFG["d3"]["kernel_model"] and x["key"] == f"dash-s{CFG['d3']['width']}"
         and x["batch_size"] == CFG["d3"]["default_batch"]}
    if "fla" in k and "torch" in k:
        out.append(f"The fast Gated DeltaNet kernels make d3-lite {k['torch']['ms'] / k['fla']['ms']:.1f} times faster "
                   f"({k['torch']['ms'] / 1000:.2f} s to {k['fla']['ms'] / 1000:.2f} s for the dashboard's questions).")
    yo = next((x for x in d["yolo_speed"] if x["model"] == "yolo26n" and x["imgsz"] == 640 and x["batch"] == 1
               and x["precision"] == "fp16" and x.get("oc_per_s") is not None), None)
    do = next((x for x in d["d3_speed"] if x["model"] == "d3-lite" and x["kernels"] == "fla" and x["key"] == f"dash-s{CFG['d3']['width']}"
               and x["batch_size"] == CFG["d3"]["default_batch"] and x.get("oc_per_s") is not None), None)
    if do and do["oc_per_s"] > 1:
        out.append(f"With the clocks locked at 25 W, d3-lite keeps the board at its current limit: the over-current alarm, which "
                   f"briefly slows CPU and GPU, fired {do['oc_per_s']:.0f} times a second"
                   + (f" (YOLO26n: {yo['oc_per_s']:.0f})" if yo else "") + ". D3's times include this throttling, as sustained use would.")
    out += findings_d1(d)
    for why in [*CFG["d3"].get("excluded", {}).values(), *CFG.get("d1", {}).get("excluded", {}).values()]:
        out.append(why)
    return out


def findings_d1(d):
    """d1 against D3 (and YOLO), where d1 was measured."""
    out = []
    w, bs = CFG["d1"]["width"], CFG["d3"]["default_batch"]
    at = {(x["model"], x["kernels"], x["key"]): x for x in d["d1_speed"]}
    d1 = at.get(("d1-2B", "eager", f"dash-s{w}"))
    dl = next((x for x in d["d3_speed"] if x["model"] == "d3-lite" and x["kernels"] == "fla" and x["key"] == f"dash-s{w}"
               and x["batch_size"] == bs), None)
    if d1 and dl:
        faster = dl["ms"] / d1["ms"]
        out.append(f"d1-2B answers the dashboard's {d1['n_questions']} questions in {d1['ms'] / 1000:.2f} s, d3-lite in "
                   f"{dl['ms'] / 1000:.2f} s: " + (f"d1-2B is {faster:.1f} times faster" if faster >= 1.1 else
                                                   f"d3-lite is {1 / faster:.1f} times faster" if faster <= 0.9 else "about the same")
                   + (f", with {joules(d1['energy_j'])} against {joules(dl['energy_j'])} per answer round" if d1.get("energy_j") and dl.get("energy_j") else "")
                   + (f" and {d1['mem_mb'] / 1024:.1f} GB of memory against {dl['mem_mb'] / 1024:.1f} GB" if d1.get("mem_mb") and dl.get("mem_mb") else "")
                   + ".")
    q1, q16 = at.get(("d1-2B", "eager", f"q1-s{w}")), at.get(("d1-2B", "eager", f"q16-s{w}"))
    if q1 and q16:
        out.append(f"d1-2B reads all of a frame's questions in one pass: 16 yes/no questions take {q16['ms'] / 1000:.2f} s, "
                   f"one takes {q1['ms'] / 1000:.2f} s.")
    box = at.get(("d1-2B", "eager", f"dashbox-s{w}"))
    if d1 and box:
        out.append(f"d1-2B can also draw boxes, which D3 cannot: adding \"{CFG['d1']['boxes']}\" as a boxes question to the "
                   f"dashboard's questions takes the answer from {d1['ms'] / 1000:.2f} s to {box['ms'] / 1000:.2f} s.")
    comp = at.get(("d1-2B", "compile", f"dash-s{w}"))
    if d1 and comp:
        out.append(f"torch.compile changes d1-2B's dashboard answer from {d1['ms'] / 1000:.2f} s to {comp['ms'] / 1000:.2f} s"
                   + (f", after {comp['warmup_s']:.0f} s of compiling and warming up" if comp.get("warmup_s") else "") + ".")
    return out


def analyse(run):
    base, jobs, blocks, env, cfg = load(run)
    OC.clear()
    OC.update(oc_rates(base, jobs))
    d = {
        "run": run, "generated": time.strftime("%Y-%m-%d %H:%M"), "env": env, "blocks": blocks,
        "classes": [{"id": c, "label": CFG["classes"][c]["label"], "ask": CFG["classes"][c]["ask"]} for c in CLASSES],
        "counts": COUNTS, "config": json.loads(json.dumps(cfg)),
        "datasets": {n: {"title": ds["title"], "note": ds.get("note"), "images": len(ds["items"]),
                         "pos": {c: sum(1 for it in ds["items"] if it["gt"].get(c) == 1) for c in CLASSES},
                         "neg": {c: sum(1 for it in ds["items"] if it["gt"].get(c) == 0) for c in CLASSES}}
                     for n in ("coco", "openimages", "webcam") if (ds := common.dataset(n))},
        "yolo_speed": yolo_speed(jobs), "d3_speed": d3_speed(jobs), "d1_speed": d3_speed(jobs, runner="d1"),
        "accuracy": accuracy(jobs), "replay": replay(jobs), "coldstart": coldstart(jobs),
        "power": {"yolo": yolo_speed(jobs, "power"), "d3": d3_speed(jobs, "power"), "d1": d3_speed(jobs, "power", "d1")},
        "failures": failures(jobs), "jobs_total": len(jobs),
        "dashboard_questions": common.read_json(os.path.join(common.DEMO_MODELS, "d3_questions.json"), {}).get("questions", []),
    }
    times = defaultdict(list)
    for r in ok(jobs, "accuracy"):
        j = r["job"]
        if j["runner"] not in QA:
            continue
        for ds_name, rows in r["raw"]["datasets"].items():
            times[f"{ds_name}:{j['model']}-{j['size']}"] += [x["ms"] for x in rows]
    d["accuracy_times"] = {k: rnd(float(np.median(v)), 1) for k, v in times.items() if v}
    d["findings"] = findings(d)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    a = ap.parse_args()
    d = analyse(a.run)
    os.makedirs(common.OUT, exist_ok=True)
    common.atomic_json(os.path.join(common.OUT, f"report-{a.run}.json"), d)
    tpl = open(os.path.join(common.SRC, "report_template.html"), encoding="utf-8").read()
    d3js = open(os.path.join(common.SRC, "d3.min.js"), encoding="utf-8").read()
    data = json.dumps(d, separators=(",", ":")).replace("</", "<\\/")
    html = tpl.replace("/*__D3__*/", d3js).replace("__DATA__", data)
    path = os.path.join(common.OUT, f"report-{a.run}.html")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(html)
    os.replace(path + ".tmp", path)
    print(f"report: {path} ({len(html) // 1024} KB; {len(d['failures'])} failed jobs)")


if __name__ == "__main__":
    main()
