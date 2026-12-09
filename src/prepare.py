"""Prepare everything the runs need, once, into cache/ (each step skips what is already there).

  python src/prepare.py [all | coco | openimages | webcam | yolo | d3 | d1] ...

coco        a seeded sample of COCO val2017 with at least N images per class, and its answer key
openimages  a seeded sample of Open Images V7 validation images with human-verified present/absent labels
webcam      the labelled frames of the desk clip (from the studio) as a dataset
yolo        YOLO26 n/s/m exported to ONNX (FP32, FP16) and built into TensorRT engines for every size and batch
d3          d3-edge and d3-nano from the Hugging Face Hub; their code is compared with the reviewed d3-lite code
d1          Liquid AI's d1 models from the Hub at the revision bench.toml pins; a hash of each code file is recorded
"""
import csv
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, CFG, CLASSES, DEMO_MODELS, atomic_json, d1_dir, d3_dir, read_json, yolo_dir, yolo_engine, yolo_name  # noqa: E402

ACC = CFG["accuracy"]
UA = {"User-Agent": "vision-bench/1.0"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def fetch(url, dest, tries=3):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(dest + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(dest + ".part", dest)
            return dest
        except OSError as exc:
            if k == tries - 1:
                raise RuntimeError(f"download failed: {url}: {exc}") from exc
            time.sleep(2 + 3 * k)


def fetch_many(pairs, what):
    done = [0]

    def one(p):
        fetch(*p)
        done[0] += 1
        if done[0] % 100 == 0:
            log(f"  {what}: {done[0]}/{len(pairs)}")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, pairs))


# ------------------------------------------------------------------------------------------------ COCO
def coco():
    out = os.path.join(CACHE, "datasets", "coco.json")
    if os.path.exists(out):
        log("coco: ready")
        return
    base = os.path.join(CACHE, "coco")
    ann_path = os.path.join(base, "instances_val2017.json")
    if not os.path.exists(ann_path):
        log("coco: downloading annotations (250 MB)")
        z = fetch("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", os.path.join(base, "ann.zip"))
        with zipfile.ZipFile(z) as zf, zf.open("annotations/instances_val2017.json") as src, open(ann_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.remove(z)
    ann = json.load(open(ann_path))
    cat = {c["id"]: c["name"] for c in ann["categories"]}
    want = {CFG["classes"][c]["coco"]: c for c in CLASSES}
    images = {im["id"]: im for im in ann["images"]}
    present = {i: {} for i in images}         # class -> largest instance share of the image
    persons = {i: 0 for i in images}
    crowd = set()
    for a in ann["annotations"]:
        name = cat[a["category_id"]]
        im = images[a["image_id"]]
        if name in want:
            c = want[name]
            share = a["area"] / (im["width"] * im["height"])
            present[a["image_id"]][c] = max(present[a["image_id"]].get(c, 0), share)
        if name == "person":
            if a.get("iscrowd"):
                crowd.add(a["image_id"])
            else:
                persons[a["image_id"]] += 1

    rng = random.Random(ACC["seed"])
    ids = sorted(images)
    chosen, order = [], []
    have = {c: 0 for c in CLASSES}
    by_rarity = sorted(CLASSES, key=lambda c: sum(1 for i in ids if c in present[i]))
    for c in by_rarity:
        pool = [i for i in ids if c in present[i] and i not in chosen]
        rng.shuffle(pool)
        for i in pool[: max(0, ACC["coco_min_positives"] - have[c])]:
            chosen.append(i)
            for k in present[i]:
                have[k] += 1
    taken = set(chosen)
    rest = [i for i in ids if i not in taken]
    rng.shuffle(rest)
    chosen += rest[: max(0, ACC["coco_images"] - len(chosen))]
    chosen.sort()

    log(f"coco: downloading {len(chosen)} images")
    fetch_many([(f"http://images.cocodataset.org/val2017/{images[i]['file_name']}",
                 os.path.join(base, "images", images[i]["file_name"])) for i in chosen], "coco")
    vis = ACC["visible_area"]
    items = []
    for i in chosen:
        im = images[i]
        n = persons[i]
        people = "3+" if i in crowd or n >= 3 else str(n)
        items.append({
            "id": f"coco-{i}", "path": f"coco/images/{im['file_name']}", "w": im["width"], "h": im["height"],
            "gt": {c: int(c in present[i]) for c in CLASSES},
            "visible": {c: (1 if present[i][c] >= vis else None) if c in present[i] else 0 for c in CLASSES},
            "people": people,
        })
    atomic_json(out, {"name": "coco", "title": "COCO val2017 sample", "seed": ACC["seed"], "items": items,
                      "note": "YOLO26 was trained on COCO (train2017); these are validation images it has not seen, "
                              "but they come from the same distribution."})
    log("coco: positives per class", {c: sum(it["gt"][c] for it in items) for c in CLASSES})


# ------------------------------------------------------------------------------------------------ Open Images
def openimages():
    out = os.path.join(CACHE, "datasets", "openimages.json")
    if os.path.exists(out):
        log("openimages: ready")
        return
    base = os.path.join(CACHE, "openimages")
    log("openimages: downloading label files")
    desc = fetch("https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv", os.path.join(base, "classes.csv"))
    labels = fetch("https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv",
                   os.path.join(base, "val-labels.csv"))
    meta = fetch("https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
                 os.path.join(base, "val-images.csv"))
    mid = {}
    with open(desc, newline="") as f:
        for row in csv.reader(f):
            mid.setdefault(row[1], row[0])
    need = {}
    for c in CLASSES:
        spec = CFG["classes"][c]
        for name in spec["oi"] + spec.get("oi_absent", []):
            if name not in mid:
                raise SystemExit(f"Open Images has no class named {name!r} (bench.toml, class {c})")
        need[c] = ({mid[n] for n in spec["oi"]}, {mid[n] for n in spec.get("oi_absent", spec["oi"])})
    relevant = set().union(*[p | a for p, a in need.values()])
    verified = {}
    with open(labels, newline="") as f:
        for row in csv.DictReader(f):
            if row["LabelName"] in relevant:
                verified.setdefault(row["ImageID"], {})[row["LabelName"]] = int(row["Confidence"] == "1")
    upright = set()
    with open(meta, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("Rotation", "") in ("", "0", "0.0"):
                upright.add(row["ImageID"])

    def status(v, c):
        pos, absent = need[c]
        if any(v.get(m) == 1 for m in pos):
            return 1
        if all(v.get(m) == 0 for m in absent):
            return 0
        return None

    table = {}
    for img, v in verified.items():
        if img in upright:
            st = {c: status(v, c) for c in CLASSES}
            if any(s is not None for s in st.values()):
                table[img] = st
    rng = random.Random(ACC["seed"])
    ids = sorted(table)
    rng.shuffle(ids)
    known = {i: sum(s is not None for s in table[i].values()) for i in ids}
    ids.sort(key=lambda i: -known[i])  # stable: random order within equal counts
    chosen, picked = [], set()
    count = {(c, s): 0 for c in CLASSES for s in (0, 1)}
    k_min = ACC["oi_min_each"]
    while len(chosen) < ACC["oi_images"]:
        gaps = [(k_min - count[cs], cs) for cs in count if count[cs] < k_min]
        if gaps:
            _, (c, s) = max(gaps)
            nxt = next((i for i in ids if i not in picked and table[i][c] == s), None)
            if nxt is None:
                count[(c, s)] = k_min  # not enough verified images of this kind: take what exists
                continue
        else:
            nxt = next((i for i in ids if i not in picked), None)
            if nxt is None:
                break
        picked.add(nxt)
        chosen.append(nxt)
        for c in CLASSES:
            if table[nxt][c] is not None:
                count[(c, table[nxt][c])] += 1

    log(f"openimages: downloading {len(chosen)} images")
    fetch_many([(f"https://open-images-dataset.s3.amazonaws.com/validation/{i}.jpg",
                 os.path.join(base, "images", f"{i}.jpg")) for i in chosen], "openimages")
    items = [{"id": f"oi-{i}", "path": f"openimages/images/{i}.jpg", "gt": table[i], "visible": table[i], "people": None}
             for i in sorted(chosen)]
    atomic_json(out, {"name": "openimages", "title": "Open Images V7 validation sample", "seed": ACC["seed"],
                      "items": items, "note": "Human-verified image-level labels; a class counts only where a person "
                                              "verified it present or absent."})
    log("openimages: present/absent per class",
        {c: (sum(it["gt"][c] == 1 for it in items), sum(it["gt"][c] == 0 for it in items)) for c in CLASSES})


# ------------------------------------------------------------------------------------------------ webcam
def webcam(quiet=False):
    """The studio's labels as a dataset. Returns the number of labelled frames (0 if none yet)."""
    labels = read_json(os.path.join(CACHE, "webcam", "labels.json"))
    frames = read_json(os.path.join(CACHE, "webcam", "frames.json"))
    if not labels or not frames:
        if not quiet:
            log("webcam: no labels yet (studio, step 2)")
        return 0
    items = []
    for f in frames["frames"]:
        lab = labels["frames"].get(str(f["k"]))
        if not lab or lab.get("skip"):
            continue
        gt = {c: int(c in lab["present"]) for c in CLASSES}
        items.append({"id": f"cam-{f['k']:03d}", "path": f"webcam/frames/{f['k']:03d}.jpg", "gt": gt, "visible": gt,
                      "people": lab["people"], "t": f["t"]})
    atomic_json(os.path.join(CACHE, "datasets", "webcam.json"), {
        "name": "webcam", "title": "Desk webcam (frames labelled by hand)", "items": items,
        "labelled": len(labels["frames"]), "frames": len(frames["frames"]),
        "note": "Frames from one 2-minute clip at one desk: close to the real use, but few and correlated."})
    if not quiet:
        log(f"webcam: {len(items)} labelled frames ({len(labels['frames'])} of {len(frames['frames'])} done)")
    return len(items)


# ------------------------------------------------------------------------------------------------ YOLO
def yolo():
    y = CFG["yolo"]
    os.makedirs(yolo_dir("onnx"), exist_ok=True)
    os.makedirs(yolo_dir("engines"), exist_ok=True)
    plan = [(m, s, 1) for m in y["models"] for s in y["imgsz"]] + [(y["batch_model"], 640, b) for b in y["batches"]]
    todo = [(m, s, b, p) for m, s, b in plan for p in y["precision"] if not os.path.exists(yolo_engine(m, s, b, p))]
    if not todo:
        log("yolo: all engines ready")
        return
    for m, s, b in plan:
        fp32 = yolo_dir("onnx", yolo_name(m, s, b, "fp32") + ".onnx")
        fp16 = yolo_dir("onnx", yolo_name(m, s, b, "fp16") + ".onnx")
        if not os.path.exists(fp32):
            export_onnx(m, s, b, fp32)
        if not os.path.exists(fp16):
            to_fp16(fp32, fp16)
    for m, s, b, p in todo:
        build_engine(yolo_dir("onnx", yolo_name(m, s, b, p) + ".onnx"), yolo_engine(m, s, b, p))


def export_onnx(model, imgsz, batch, dest):
    from ultralytics import YOLO

    wdir = yolo_dir("weights")
    os.makedirs(wdir, exist_ok=True)
    pt = os.path.join(wdir, f"{model}.pt")
    if not os.path.exists(pt):
        local = os.path.join(DEMO_MODELS, f"{model}.pt")
        if os.path.exists(local):
            shutil.copy(local, pt)
        else:
            cwd = os.getcwd()
            os.chdir(wdir)  # Ultralytics downloads the weights into the working directory
            YOLO(f"{model}.pt")
            os.chdir(cwd)
    log(f"yolo: export {os.path.basename(dest)}")
    tmp = os.path.join(wdir, f"tmp-{model}")
    os.makedirs(tmp, exist_ok=True)
    shutil.copy(pt, os.path.join(tmp, f"{model}.pt"))
    path = YOLO(os.path.join(tmp, f"{model}.pt")).export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False,
                                                         batch=batch, verbose=False)
    shutil.move(path, dest)
    shutil.rmtree(tmp)


def to_fp16(src, dest):
    import onnx
    from onnxconverter_common import float16

    log(f"yolo: FP16 {os.path.basename(dest)}")
    model = float16.convert_float_to_float16(onnx.load(src), keep_io_types=True)
    onnx.save(model, dest)


def build_engine(onnx_path, dest):
    import tensorrt as trt

    t0 = time.time()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"TensorRT could not build {onnx_path}")
    with open(dest + ".part", "wb") as f:
        f.write(blob)
    os.replace(dest + ".part", dest)
    meta = read_json(yolo_dir("engines", "build.json"), {})
    meta[os.path.basename(dest)] = {"seconds": round(time.time() - t0, 1), "bytes": int(blob.nbytes), "tensorrt": trt.__version__}
    atomic_json(yolo_dir("engines", "build.json"), meta, indent=1)
    log(f"yolo: engine {os.path.basename(dest)} in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------ D3
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def d3():
    from huggingface_hub import HfApi, snapshot_download

    reviewed = d3_dir("d3-lite")
    report = read_json(os.path.join(CACHE, "models", "d3-code.json"), {})
    for name in CFG["d3"]["models"]:
        dest = d3_dir(name)
        if name == "d3-lite" and dest.startswith(DEMO_MODELS):
            log("d3: d3-lite from the dashboard (read-only)")
            continue
        if not os.path.exists(os.path.join(dest, ".complete")):
            repo = f"{CFG['d3']['hub']}/{name}"
            sha = HfApi().model_info(repo).sha
            log(f"d3: downloading {repo} @ {sha[:10]}")
            snapshot_download(repo, revision=sha, local_dir=dest, ignore_patterns=["assets/*", "*.png", "*.mp4"])
            with open(os.path.join(dest, ".complete"), "w") as f:
                f.write(sha)
        # Code that runs in process (trust_remote_code): same as the reviewed d3-lite package, or listed for review.
        diff = {}
        for fn in sorted(os.listdir(dest)):
            if fn.endswith(".py"):
                mine, ref = os.path.join(dest, fn), os.path.join(reviewed, fn)
                if not os.path.exists(ref):
                    diff[fn] = "not in d3-lite"
                elif sha256(mine) != sha256(ref):
                    diff[fn] = "differs from d3-lite"
        report[name] = {"revision": open(os.path.join(dest, ".complete")).read().strip(), "code_vs_lite": diff or "identical"}
        log(f"d3: {name} code vs reviewed d3-lite: {diff or 'identical'}")
    atomic_json(os.path.join(CACHE, "models", "d3-code.json"), report, indent=1)


def d1():
    """d1 models at the pinned revision. Their code runs in process (trust_remote_code): the sha256 of every code
    file is recorded in d1-code.json, so a run shows exactly which code it ran."""
    from huggingface_hub import snapshot_download

    report = read_json(os.path.join(CACHE, "models", "d1-code.json"), {})
    for name in CFG["d1"]["models"]:
        dest, rev = d1_dir(name), CFG["d1"]["revision"][name]
        done = os.path.join(dest, ".complete")
        if not (os.path.exists(done) and open(done).read().strip() == rev):
            repo = f"{CFG['d1']['hub']}/{name}"
            log(f"d1: downloading {repo} @ {rev[:10]}")
            snapshot_download(repo, revision=rev, local_dir=dest,
                              ignore_patterns=["assets/*", ".eval_results/*", "*.png", "*.webp", "*.mp4"])
            with open(done, "w") as f:
                f.write(rev)
        code = {fn: sha256(os.path.join(dest, fn)) for fn in sorted(os.listdir(dest)) if fn.endswith(".py")}
        report[name] = {"revision": rev, "code_files": len(code), "code_sha256": code}
        log(f"d1: {name} @ {rev[:10]}, {len(code)} code files hashed")
    atomic_json(os.path.join(CACHE, "models", "d1-code.json"), report, indent=1)


STEPS = {"coco": coco, "openimages": openimages, "webcam": webcam, "yolo": yolo, "d3": d3, "d1": d1}

if __name__ == "__main__":
    steps = sys.argv[1:] or ["all"]
    if "all" in steps:
        steps = ["d3", "d1", "coco", "openimages", "webcam", "yolo"]
    for s in steps:
        STEPS[s]()
    log("prepare: done", " ".join(steps))
