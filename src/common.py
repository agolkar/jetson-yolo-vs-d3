"""Shared pieces of the benchmark: configuration, paths, datasets, and the telemetry sampler.

The sampler runs as its own process (python common.py sample <file> <hz>) so reading sysfs never competes with the
model for Python's lock. Runners mark windows with time.monotonic(), which is the same clock in every process.
"""
import glob
import json
import os
import signal
import subprocess
import sys
import time
import tomllib

SRC = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("CACHE", "/work/cache")
RESULTS = os.environ.get("RESULTS", "/work/results")
OUT = os.environ.get("OUT", "/work/out")
DEMO_MODELS = "/work/models"  # read-only: d3_questions.json, and local copies of d3-lite and yolo26n.pt if given

CFG = tomllib.load(open(os.path.join(SRC, "bench.toml"), "rb"))
CLASSES = list(CFG["classes"])
COUNTS = list(CFG["count"]["choices"])

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]
CLASS_INDEX = [COCO80.index(CFG["classes"][c]["coco"]) for c in CLASSES]  # YOLO output row of each class


def atomic_json(path, obj, indent=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------ paths
def yolo_dir(*parts):
    return os.path.join(CACHE, "models", "yolo", *parts)


def yolo_name(model, imgsz, batch, precision):
    return f"{model}-{imgsz}-b{batch}-{precision}"


def yolo_engine(model, imgsz, batch, precision):
    return yolo_dir("engines", yolo_name(model, imgsz, batch, precision) + ".engine")


def d3_dir(name):
    if name == "d3-lite" and os.path.exists(os.path.join(DEMO_MODELS, "d3-lite", "d3_runtime.py")):
        return os.path.join(DEMO_MODELS, "d3-lite")
    return os.path.join(CACHE, "models", name)


def d1_dir(name):
    return os.path.join(CACHE, "models", name)


def dataset(name):
    """[{id, path, gt: {class: 1|0|None}, visible: {class: 1|0|None}, people: '0'..'3+'|None}] of a prepared set."""
    data = read_json(os.path.join(CACHE, "datasets", f"{name}.json"))
    if data is None:
        return None
    for item in data["items"]:
        item["path"] = os.path.join(CACHE, item["path"])
    return data


def webcam_clip():
    meta = read_json(os.path.join(CACHE, "webcam", "clip.json"))
    if meta is None:
        return None, None
    return meta, os.path.join(CACHE, "webcam", "clip.mjpeg")


# ------------------------------------------------------------------------------------------------ telemetry
def _read(path, cast=int):
    try:
        with open(path) as f:
            return cast(f.read().strip())
    except (OSError, ValueError):
        return None


def sensors():
    """Which sysfs files to sample on this board (found once, by name, so hwmon numbering does not matter)."""
    s = {"rails": [], "temps": [], "cpus": sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))}
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if _read(os.path.join(h, "name"), str) == "ina3221":
            for i in range(1, 9):
                label = _read(os.path.join(h, f"in{i}_label"), str)
                if label and os.path.exists(os.path.join(h, f"curr{i}_input")):
                    s["rails"].append((label, os.path.join(h, f"in{i}_input"), os.path.join(h, f"curr{i}_input")))
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        s["temps"].append((_read(os.path.join(z, "type"), str), os.path.join(z, "temp")))
    s["gpu_load"] = next(iter(glob.glob("/sys/devices/platform/gpu.0/load")), None)
    s["gpu_freq"] = next(iter(glob.glob("/sys/devices/platform/gpu.0/devfreq/*/cur_freq")), None)
    s["emc_freq"] = next(iter(glob.glob("/sys/class/devfreq/bwmgr/cur_freq")), None)
    return s


COLUMNS = ["t", "p_in", "p_cpu_gpu", "p_soc", "gpu_load", "gpu_mhz", "cpu_load", "cpu_mhz", "emc_mhz", "temp_max",
           "mem_avail_mb"]


def _sample_loop(path, hz):
    s = sensors()
    rail = {label: (v, c) for label, v, c in s["rails"]}
    order = ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
    stop = []
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    prev = None
    with open(path, "w", buffering=1 << 16) as f:
        f.write(",".join(COLUMNS) + "\n")
        period = 1.0 / hz
        nxt = time.monotonic()
        while not stop:
            t = time.monotonic()
            row = [round(t, 4)]
            for name in order:
                if name in rail:
                    v, c = _read(rail[name][0]), _read(rail[name][1])
                    row.append(round(v * c / 1000.0) if v is not None and c is not None else "")
                else:
                    row.append("")
            load = _read(s["gpu_load"]) if s["gpu_load"] else None
            row.append(round(load / 10.0, 1) if load is not None else "")
            freq = _read(s["gpu_freq"]) if s["gpu_freq"] else None
            row.append(round(freq / 1e6) if freq else "")
            with open("/proc/stat") as st:
                parts = [int(x) for x in st.readline().split()[1:]]
            idle, total = parts[3] + parts[4], sum(parts)
            row.append(round(100.0 * (1 - (idle - prev[0]) / max(1, total - prev[1])), 1) if prev else "")
            prev = (idle, total)
            freqs = [_read(p) for p in s["cpus"]]
            freqs = [x for x in freqs if x]
            row.append(round(sum(freqs) / len(freqs) / 1000) if freqs else "")
            emc = _read(s["emc_freq"]) if s["emc_freq"] else None
            row.append(round(emc / 1e6) if emc else "")
            temps = [_read(p) for _, p in s["temps"]]
            temps = [x for x in temps if x is not None and x > -40000]
            row.append(round(max(temps) / 1000.0, 1) if temps else "")
            with open("/proc/meminfo") as m:
                for line in m:
                    if line.startswith("MemAvailable:"):
                        row.append(int(line.split()[1]) // 1024)
                        break
            f.write(",".join(str(x) for x in row) + "\n")
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))


class Sampler:
    """Telemetry in a separate process; windows are cut out afterwards with stats(t0, t1)."""

    def __init__(self, path, hz=None):
        self.path = path
        hz = hz or CFG["run"]["sample_hz"]
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "sample", path, str(hz)])
        time.sleep(0.3)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            self.proc.wait(5)
        return load_samples(self.path)


def load_samples(path):
    import numpy as np

    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            vals = line.rstrip("\n").split(",")
            if len(vals) == len(COLUMNS):
                rows.append([float(v) if v != "" else np.nan for v in vals])
    return np.array(rows).reshape(-1, len(COLUMNS))


def window_stats(samples, t0, t1, idle_w=None):
    """Mean power (W), energy (J) over [t0, t1], and the load, clock, temperature and memory seen in that window."""
    import numpy as np

    col = {c: i for i, c in enumerate(COLUMNS)}
    w = samples[(samples[:, 0] >= t0) & (samples[:, 0] <= t1)]
    if len(w) < 2:
        return None

    def mean(c):
        v = w[:, col[c]]
        v = v[~np.isnan(v)]
        return float(v.mean()) if v.size else None

    def mx(c):
        v = w[:, col[c]]
        v = v[~np.isnan(v)]
        return float(v.max()) if v.size else None

    dur = t1 - t0
    p_in = mean("p_in")
    energy = p_in / 1000.0 * dur if p_in is not None else None
    out = {
        "seconds": round(dur, 3),
        "samples": int(len(w)),
        "power_w": round(mean("p_in") / 1000.0, 3) if mean("p_in") is not None else None,
        "power_cpu_gpu_w": round(mean("p_cpu_gpu") / 1000.0, 3) if mean("p_cpu_gpu") is not None else None,
        "power_soc_w": round(mean("p_soc") / 1000.0, 3) if mean("p_soc") is not None else None,
        "energy_j": round(energy, 3) if energy is not None else None,
        "gpu_load": mean("gpu_load"), "gpu_mhz": mean("gpu_mhz"), "cpu_load": mean("cpu_load"),
        "cpu_mhz": mean("cpu_mhz"), "emc_mhz": mean("emc_mhz"),
        "temp_max_c": mx("temp_max"), "mem_avail_min_mb": None,
    }
    v = w[:, col["mem_avail_mb"]]
    v = v[~np.isnan(v)]
    if v.size:
        out["mem_avail_min_mb"] = float(v.min())
    if idle_w is not None and out["power_w"] is not None:
        out["power_above_idle_w"] = round(out["power_w"] - idle_w, 3)
        out["energy_above_idle_j"] = round(max(0.0, (out["power_w"] - idle_w) * dur), 3)
    return out


def trace(samples, t0, t1, every_s=0.25):
    """A thinned power/load/temperature trace of a window for the report's time charts."""
    import numpy as np

    col = {c: i for i, c in enumerate(COLUMNS)}
    w = samples[(samples[:, 0] >= t0) & (samples[:, 0] <= t1)]
    out, last = [], -1e9
    for row in w:
        if row[0] - last >= every_s:
            last = row[0]
            out.append([round(row[0] - t0, 2)] + [None if np.isnan(row[col[c]]) else round(float(row[col[c]]), 1)
                                                  for c in ("p_in", "gpu_load", "gpu_mhz", "temp_max", "mem_avail_mb")])
    return out


def temp_max_now():
    temps = [_read(p) for _, p in sensors()["temps"]]
    temps = [t for t in temps if t is not None and t > -40000]
    return max(temps) / 1000.0 if temps else None


def mem_total_mb():
    with open("/proc/meminfo") as m:
        return int(m.readline().split()[1]) // 1024


def mem_available_mb():
    with open("/proc/meminfo") as m:
        for line in m:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return None


def process_start_monotonic():
    """When this process started, on the time.monotonic() clock (for cold-start timing that includes Python start)."""
    with open("/proc/self/stat") as f:
        start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
    with open("/proc/uptime") as f:
        uptime = float(f.read().split()[0])
    age = uptime - start_ticks / os.sysconf("SC_CLK_TCK")
    return time.monotonic() - age


def clocks_snapshot():
    """Clock limits now in force (to record whether clocks were locked and at what)."""
    snap = {}
    gpu = glob.glob("/sys/devices/platform/gpu.0/devfreq/*")
    if gpu:
        for k in ("min_freq", "max_freq", "cur_freq"):
            v = _read(os.path.join(gpu[0], k))
            snap[f"gpu_{k}_mhz"] = round(v / 1e6) if v else None
    for k in ("scaling_min_freq", "scaling_max_freq"):
        v = _read(f"/sys/devices/system/cpu/cpu0/cpufreq/{k}")
        snap[f"cpu_{k.split('_')[1]}_mhz"] = round(v / 1000) if v else None
    v = _read("/sys/class/devfreq/bwmgr/cur_freq")
    snap["emc_cur_mhz"] = round(v / 1e6) if v else None
    return snap


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "sample":
    _sample_loop(sys.argv[2], float(sys.argv[3]))
