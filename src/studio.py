"""Webcam studio for the benchmark: record the 2-minute desk clip, then label frames of it in the browser.

The clip is stored exactly as the camera sends it (MJPEG frames, no re-encoding) in cache/webcam/, with a timestamp
per frame. Labels go to cache/webcam/labels.json after every saved frame. Nothing leaves the Jetson.
Run inside the vision-bench:base image:  python src/studio.py   (port 8090; ./bench.sh studio does this)
"""
import json
import os
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("CACHE", "/work/cache")
OUT = os.path.join(CACHE, "webcam")
CAM = os.environ.get("CAM", "/dev/video0")
W, H, FPS = 1280, 720, 30
PORT = int(os.environ.get("STUDIO_PORT", "8090"))

CFG = tomllib.load(open(os.path.join(HERE, "bench.toml"), "rb"))
SECONDS = int(os.environ.get("STUDIO_SECONDS") or CFG["webcam"]["seconds"])
N_LABEL = int(CFG["webcam"]["label_frames"])
CLASSES = [{"id": k, "label": v["label"]} for k, v in CFG["classes"].items()]
COUNTS = list(CFG["count"]["choices"].keys())

# What to do while the camera records: varied scenes give the labelled frames their spread (present and absent).
PROMPTS = [
    (0, "Sit at your desk as usual, facing your screen"),
    (15, "Look straight into the camera"),
    (30, "Pick up your phone and use it"),
    (45, "Drink from a cup or bottle, or hold one up"),
    (60, "Read a book, or hold one up to the camera"),
    (75, "Leave the frame completely and stay out of view"),
    (90, "Come back and sit down; if someone is around, ask them to join"),
    (105, "Hold up whatever objects are near you, then wave goodbye"),
]


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


class Camera:
    """Opens the camera on demand, keeps the newest raw JPEG, appends every frame to the clip while recording."""

    def __init__(self):
        self.lock = threading.Condition()
        self.thread = None
        self.latest = None
        self.seq = 0
        self.viewers = 0
        self.last_view = 0.0
        self.rec = None  # dict while recording
        self.status = {"recording": False, "error": None, "raw": None, "name": None}

    def ensure(self):
        with self.lock:
            self.last_view = time.monotonic()
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()

    def _open(self):
        cap = cv2.VideoCapture(CAM, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand over the camera's own JPEG bytes
        return cap

    def _loop(self):
        cap = self._open()
        if not cap.isOpened():
            self.status["error"] = f"cannot open {CAM} (is the dashboard running? ./demo.sh stop)"
            return
        self.status["error"] = None
        try:
            name = open(f"/sys/class/video4linux/{os.path.basename(CAM)}/name").read().strip()
        except OSError:
            name = CAM
        self.status["name"] = name
        try:
            while True:
                ok, buf = cap.read()
                now = time.monotonic()
                if not ok:
                    self.status["error"] = "camera stopped delivering frames"
                    time.sleep(0.5)
                    cap.release()
                    cap = self._open()
                    continue
                if buf.ndim == 3:  # this OpenCV build decoded anyway: re-encode once, at high quality
                    self.status["raw"] = False
                    blob = cv2.imencode(".jpg", buf, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                else:
                    self.status["raw"] = True
                    blob = buf.tobytes()
                with self.lock:
                    self.latest = blob
                    self.seq += 1
                    self.lock.notify_all()
                    rec = self.rec
                if rec is not None:
                    self._append(rec, blob, now)
                idle = now - self.last_view > 8 and self.viewers == 0 and self.rec is None
                if idle:
                    break
        finally:
            cap.release()

    def _append(self, rec, blob, now):
        t = now - rec["t0"]
        if t >= SECONDS:
            self._finish(rec)
            return
        rec["offsets"].append(rec["f"].tell())
        rec["sizes"].append(len(blob))
        rec["t"].append(round(t, 4))
        rec["f"].write(blob)

    def start_recording(self):
        with self.lock:
            if self.rec is not None:
                return False
            os.makedirs(OUT, exist_ok=True)
            f = open(os.path.join(OUT, "clip.mjpeg.part"), "wb")
            self.rec = {"f": f, "t0": time.monotonic(), "offsets": [], "sizes": [], "t": [], "started": time.time()}
            self.status["recording"] = True
        self.ensure()
        return True

    def _finish(self, rec):
        with self.lock:
            if self.rec is not rec:
                return
            self.rec = None
        rec["f"].close()
        os.replace(os.path.join(OUT, "clip.mjpeg.part"), os.path.join(OUT, "clip.mjpeg"))
        n = len(rec["t"])
        dur = rec["t"][-1] - rec["t"][0] if n > 1 else 0
        meta = {
            "device": CAM, "camera": self.status["name"], "width": W, "height": H, "requested_fps": FPS,
            "frames": n, "duration_s": dur, "fps": round((n - 1) / dur, 2) if dur else 0,
            "raw_mjpeg": self.status["raw"], "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec["started"])),
            "prompts": [{"t": t, "text": p} for t, p in PROMPTS],
            "offsets": rec["offsets"], "sizes": rec["sizes"], "t": rec["t"],
        }
        atomic_json(os.path.join(OUT, "clip.json"), meta)
        extract_label_frames(meta)
        self.status["recording"] = False

    def progress(self):
        rec = self.rec
        if rec is None:
            return None
        return {"elapsed": round(time.monotonic() - rec["t0"], 2), "frames": len(rec["t"])}


def extract_label_frames(meta):
    """N_LABEL frames evenly spread over the clip, written as the camera's own JPEGs. Resets the labels."""
    fdir = os.path.join(OUT, "frames")
    os.makedirs(fdir, exist_ok=True)
    for name in os.listdir(fdir):
        os.remove(os.path.join(fdir, name))
    t = np.array(meta["t"])
    picks = []
    with open(os.path.join(OUT, "clip.mjpeg"), "rb") as f:
        for k in range(N_LABEL):
            want = t[0] + (k + 0.5) * meta["duration_s"] / N_LABEL
            i = int(np.abs(t - want).argmin())
            f.seek(meta["offsets"][i])
            with open(os.path.join(fdir, f"{k:03d}.jpg"), "wb") as out:
                out.write(f.read(meta["sizes"][i]))
            prompt = max((p for p in PROMPTS if p[0] <= t[i]), key=lambda p: p[0])[1]
            picks.append({"k": k, "frame": i, "t": float(t[i]), "prompt": prompt})
    atomic_json(os.path.join(OUT, "frames.json"), {"frames": picks})
    labels = os.path.join(OUT, "labels.json")
    if os.path.exists(labels):
        os.replace(labels, os.path.join(OUT, f"labels.before-{int(time.time())}.json"))


CAMERA = Camera()
LABEL_LOCK = threading.Lock()


def state():
    clip = read_json(os.path.join(OUT, "clip.json"), None)
    frames = read_json(os.path.join(OUT, "frames.json"), {"frames": []})["frames"]
    labels = read_json(os.path.join(OUT, "labels.json"), {"frames": {}})["frames"]
    return {
        "seconds": SECONDS, "prompts": [{"t": t, "text": p} for t, p in PROMPTS],
        "classes": CLASSES, "counts": COUNTS,
        "camera": dict(CAMERA.status), "progress": CAMERA.progress(),
        "clip": None if clip is None else {k: clip[k] for k in ("frames", "duration_s", "fps", "recorded_at", "camera")},
        "frames": frames, "labels": labels,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            return self.send(200, open(os.path.join(HERE, "studio.html"), "rb").read(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self.send(200, state())
        if path == "/preview.mjpg":
            return self.preview()
        if path.startswith("/frames/") and path.endswith(".jpg"):
            name = os.path.basename(path)
            p = os.path.join(OUT, "frames", name)
            if name[:-4].isdigit() and os.path.exists(p):
                return self.send(200, open(p, "rb").read(), "image/jpeg")
        self.send(404, {"error": "not found"})

    def preview(self):
        CAMERA.ensure()
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        CAMERA.viewers += 1
        seq, last = 0, 0.0
        try:
            while True:
                if CAMERA.thread is None or not CAMERA.thread.is_alive():
                    break
                with CAMERA.lock:
                    CAMERA.lock.wait_for(lambda: CAMERA.seq != seq, timeout=2)
                    seq, blob = CAMERA.seq, CAMERA.latest
                CAMERA.last_view = time.monotonic()
                if blob is None or time.monotonic() - last < 0.2:  # 5 previews a second are plenty
                    continue
                last = time.monotonic()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(blob))
                self.wfile.write(blob + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            CAMERA.viewers -= 1

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 8192:
            return self.send(413, {"error": "too large"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.send(400, {"error": "bad json"})
        if self.path == "/api/record":
            if not CAMERA.start_recording():
                return self.send(409, {"error": "already recording"})
            return self.send(200, {"ok": True})
        if self.path == "/api/label":
            return self.label(body)
        self.send(404, {"error": "not found"})

    def label(self, body):
        frames = read_json(os.path.join(OUT, "frames.json"), {"frames": []})["frames"]
        k = body.get("k")
        if not isinstance(k, int) or not 0 <= k < len(frames):
            return self.send(400, {"error": "unknown frame"})
        valid = {c["id"] for c in CLASSES}
        present = [c for c in body.get("present", []) if c in valid]
        people = body.get("people")
        if people not in COUNTS:
            return self.send(400, {"error": "people must be one of " + ", ".join(COUNTS)})
        entry = {"present": present, "people": people, "skip": bool(body.get("skip")), "saved_at": time.time()}
        with LABEL_LOCK:
            path = os.path.join(OUT, "labels.json")
            labels = read_json(path, {"classes": [c["id"] for c in CLASSES], "frames": {}})
            labels["frames"][str(k)] = entry
            atomic_json(path, labels)
        self.send(200, {"ok": True, "done": len(labels["frames"])})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(f"studio on http://0.0.0.0:{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
