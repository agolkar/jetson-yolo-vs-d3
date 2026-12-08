"""One YOLO measurement in a fresh process:  python src/yolo_runner.py <job.json> <result.json>

kinds: speed (fixed frames, per-stage times), accuracy (presence scores and people counts on a dataset),
replay (the desk clip in real time, newest frame first, like the dashboard), coldstart (process start to first result).
Telemetry is sampled by the orchestrator; this process reports its windows on the time.monotonic() clock.
"""
import os
import sys
import time

T_PROC = None
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common  # noqa: E402

    T_PROC = common.process_start_monotonic()
T_IMPORT0 = time.monotonic()

import ctypes  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import mmap  # noqa: E402
from bisect import bisect_right  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tensorrt as trt  # noqa: E402

import common  # noqa: E402,F811
from common import CFG, CLASS_INDEX, CLASSES, COUNTS  # noqa: E402

T_IMPORTED = time.monotonic()
CONF, IOU = CFG["yolo"]["conf"], CFG["yolo"]["iou"]
PERSON, PHONE = 0, common.COCO80.index("cell phone")


def cudart():
    for pat in ("/opt/venv/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so*",
                "/opt/venv/lib/python3*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*"):
        hits = sorted(glob.glob(pat))
        if hits:
            return ctypes.CDLL(hits[0])
    return ctypes.CDLL("libcudart.so")


class TrtYolo:
    """A serialized TensorRT engine with pinned host buffers; letterbox in, (B, 84, anchors) out."""

    H2D, D2H = 1, 2

    def __init__(self, path):
        cr = self.cr = cudart()
        cr.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cr.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        cr.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        cr.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        cr.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"cannot load {path}")
        self.ctx = self.engine.create_execution_context()
        self.stream = ctypes.c_void_p()
        self._ck(cr.cudaStreamCreate(ctypes.byref(self.stream)))
        self.host, self.dev = {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            hptr, dptr = ctypes.c_void_p(), ctypes.c_void_p()
            self._ck(cr.cudaHostAlloc(ctypes.byref(hptr), nbytes, 0))
            self._ck(cr.cudaMalloc(ctypes.byref(dptr), nbytes))
            self.host[name] = np.frombuffer((ctypes.c_byte * nbytes).from_address(hptr.value), dtype=dtype).reshape(shape)
            self.dev[name] = dptr
            self.ctx.set_tensor_address(name, dptr.value)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inp = name
            else:
                self.out = name
        self.batch = self.host[self.inp].shape[0]
        self.in_h, self.in_w = self.host[self.inp].shape[2:]
        self.host[self.inp][:] = 114 / 255.0
        self.geom = [None] * self.batch

    @staticmethod
    def _ck(err):
        if err != 0:
            raise RuntimeError(f"CUDA error {err}")

    def pre(self, frame, slot=0):
        h, w = frame.shape[:2]
        g = self.geom[slot]
        if g is None or g[0] != (w, h):
            r = min(self.in_w / w, self.in_h / h)
            nw, nh = round(w * r), round(h * r)
            px, py = (self.in_w - nw) // 2, (self.in_h - nh) // 2
            self.host[self.inp][slot] = 114 / 255.0
            g = self.geom[slot] = ((w, h), r, nw, nh, px, py)
        _, r, nw, nh, px, py = g
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        roi = self.host[self.inp][slot, :, py:py + nh, px:px + nw]
        for c, ch in enumerate(reversed(cv2.split(small))):
            np.multiply(ch, np.float32(1 / 255.0), out=roi[c], dtype=np.float32)

    def infer(self):
        cr, i, o = self.cr, self.inp, self.out
        self._ck(cr.cudaMemcpyAsync(self.dev[i], self.host[i].ctypes.data, self.host[i].nbytes, self.H2D, self.stream))
        if not self.ctx.execute_async_v3(self.stream.value):
            raise RuntimeError("TensorRT inference failed")
        self._ck(cr.cudaMemcpyAsync(self.host[o].ctypes.data, self.dev[o], self.host[o].nbytes, self.D2H, self.stream))
        self._ck(cr.cudaStreamSynchronize(self.stream))
        return self.host[self.out]

    def post(self, out, slot=0):
        """Boxes after NMS at the dashboard threshold: (n, 6) = x, y, w, h (input pixels), conf, class."""
        scores = out[4:]
        conf = scores.max(0)
        keep = np.flatnonzero(conf > CONF)
        if keep.size == 0:
            return np.zeros((0, 6), np.float32)
        cls = scores[:, keep].argmax(0)
        conf = conf[keep]
        b = out[:4, keep]
        boxes = np.stack([b[0] - b[2] / 2, b[1] - b[3] / 2, b[2], b[3]], 1)
        idx = np.asarray(cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(), CONF, IOU)).reshape(-1)
        return np.concatenate([boxes[idx], conf[idx, None], cls[idx, None]], 1)


def summary(ms):
    a = np.asarray(ms, float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p5": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def bench_frames(n=64):
    """The frames every speed run uses: 64 frames of the desk clip (1280x720), else COCO images."""
    meta, clip = common.webcam_clip()
    frames = []
    if meta:
        with open(clip, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            for i in np.linspace(0, meta["frames"] - 1, n).astype(int):
                o, s = meta["offsets"][i], meta["sizes"][i]
                frames.append(cv2.imdecode(np.frombuffer(mm[o:o + s], np.uint8), cv2.IMREAD_COLOR))
        return frames, "desk clip, 1280x720"
    ds = common.dataset("coco")
    for item in ds["items"][:n]:
        frames.append(cv2.imread(item["path"]))
    return frames, "COCO images"


def run_speed(det, job):
    frames, source = bench_frames()
    B = det.batch
    warm, meas = job.get("frames_n", [CFG["yolo"]["warmup_frames"], CFG["yolo"]["measure_frames"]])
    nwarm = max(1, warm // B)
    nmeas = max(1, meas // B)
    pre, inf, post, total = [], [], [], []
    k = 0
    for it in range(nwarm + nmeas):
        if it == nwarm:
            t_meas0 = time.monotonic()
        t0 = time.perf_counter()
        batch = []
        for s in range(B):
            batch.append(frames[k % len(frames)])
            det.pre(batch[-1], s)
            k += 1
        t1 = time.perf_counter()
        out = det.infer()
        t2 = time.perf_counter()
        for s in range(B):
            det.post(out[s], s)
        t3 = time.perf_counter()
        if it >= nwarm:
            pre.append((t1 - t0) * 1000)
            inf.append((t2 - t1) * 1000)
            post.append((t3 - t2) * 1000)
            total.append((t3 - t0) * 1000)
    t_meas1 = time.monotonic()
    frames_done = nmeas * B
    return {
        "frames": source, "batch": B, "measured_frames": frames_done,
        "windows": {"measure": [t_meas0, t_meas1]},
        "fps": frames_done / (t_meas1 - t_meas0),
        "batch_ms": {"pre": summary(pre), "infer": summary(inf), "post": summary(post), "total": summary(total)},
        "frame_ms": {"pre": summary(np.array(pre) / B), "infer": summary(np.array(inf) / B),
                     "post": summary(np.array(post) / B), "total": summary(np.array(total) / B)},
        "series_ms": [round(x / B, 3) for x in total],
    }


def run_accuracy(det, job):
    out = {}
    t0 = time.monotonic()
    for name in job["datasets"]:
        ds = common.dataset(name)
        if ds is None:
            continue
        rows = []
        for item in ds["items"][: job.get("limit")]:
            img = cv2.imread(item["path"], cv2.IMREAD_COLOR)
            det.pre(img)
            raw = det.infer()[0]
            scores = raw[4:]
            present = {c: round(float(scores[i].max()), 5) for c, i in zip(CLASSES, CLASS_INDEX)}
            boxes = det.post(raw)
            n = int((boxes[:, 5] == PERSON).sum())
            rows.append({"id": item["id"], "score": present, "people": "3+" if n >= 3 else str(n), "people_n": n})
        out[name] = rows
    return {"windows": {"measure": [t0, time.monotonic()]}, "datasets": out}


def run_replay(det, job):
    meta, clip = common.webcam_clip()
    t_rel = np.asarray(meta["t"]) - meta["t"][0]
    f = open(clip, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def frame(i):
        o, s = meta["offsets"][i], meta["sizes"][i]
        return cv2.imdecode(np.frombuffer(mm[o:o + s], np.uint8), cv2.IMREAD_COLOR)

    first = frame(0)
    for _ in range(30):
        det.pre(first)
        det.post(det.infer()[0])
    start = sync_start(job)
    dur = min(float(t_rel[-1]), job.get("max_seconds") or 1e9)
    rows, last = [], -1
    while True:
        now = time.monotonic() - start
        if now > dur:
            break
        i = bisect_right(t_rel, now) - 1
        if i == last:
            time.sleep(max(0.0, min(0.005, t_rel[min(i + 1, len(t_rel) - 1)] - now)))
            continue
        last = i
        t0 = time.perf_counter()
        img = frame(i)
        t1 = time.perf_counter()
        det.pre(img)
        t2 = time.perf_counter()
        raw = det.infer()[0]
        t3 = time.perf_counter()
        boxes = det.post(raw)
        t4 = time.perf_counter()
        done = time.monotonic() - start
        person = boxes[boxes[:, 5] == PERSON]
        phone = boxes[boxes[:, 5] == PHONE]
        rows.append([i, round(float(t_rel[i]), 4), round(done, 4), round((t1 - t0) * 1000, 3), round((t2 - t1) * 1000, 3),
                     round((t3 - t2) * 1000, 3), round((t4 - t3) * 1000, 3), int(len(person)),
                     round(float(person[:, 4].max()), 3) if len(person) else 0.0,
                     round(float(phone[:, 4].max()), 3) if len(phone) else 0.0])
    a = np.array(rows, float)
    lat = (a[:, 2] - a[:, 1]) * 1000
    return {
        "windows": {"measure": [start, start + dur]}, "clip_frames": int(meta["frames"]), "clip_fps": meta["fps"],
        "processed": len(rows), "fps": len(rows) / dur,
        "latency_ms": summary(lat), "decode_ms": summary(a[:, 3]), "pre_ms": summary(a[:, 4]),
        "infer_ms": summary(a[:, 5]), "post_ms": summary(a[:, 6]),
        "columns": ["frame", "t_capture", "t_done", "decode_ms", "pre_ms", "infer_ms", "post_ms", "people",
                    "person_conf", "phone_conf"],
        "rows": rows,
    }


def sync_start(job):
    """Alone: start now. In a hybrid run: say ready, then wait for the orchestrator's common start time."""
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
    det = TrtYolo(common.yolo_engine(job["model"], job["imgsz"], job.get("batch", 1), job["precision"]))
    t_loaded = time.monotonic()
    det.infer()
    # Unified memory: what loading the engine and one inference took from the system, before any frames are read.
    mem_model = mem0 - common.mem_available_mb()
    res = {"runner": "yolo", "tensorrt": trt.__version__, "engine_input": [det.batch, 3, det.in_h, det.in_w],
           "mem_model_mb": mem_model}
    if job["kind"] == "coldstart":
        frames, _ = bench_frames(1)
        det.pre(frames[0])
        det.post(det.infer()[0])
        t_first = time.monotonic()
        res.update({"import_s": T_IMPORTED - T_PROC, "load_s": t_loaded - t_load0,
                    "first_result_s": t_first - T_PROC, "windows": {"measure": [T_PROC, t_first]}})
    elif job["kind"] == "speed":
        res.update(run_speed(det, job))
    elif job["kind"] == "accuracy":
        res.update(run_accuracy(det, job))
    elif job["kind"] == "replay":
        res.update(run_replay(det, job))
    res["load_s"] = round(t_loaded - t_load0, 3)
    common.atomic_json(result_path, res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
