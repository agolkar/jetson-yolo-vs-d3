# YOLO26 vs D3 on a Jetson Orin Nano Super

A benchmark of two kinds of vision model on the same small board:

- **YOLO26** (Ultralytics; n, s and m sizes) is an object detector. It finds the objects of its 80 COCO classes
  and returns a box and a confidence for each. Here it runs as TensorRT engines.
- **D3** ([Decision 3.0](https://huggingface.co/vllm-sr/d3-lite) from vLLM Semantic Router; d3-edge and d3-lite) is a decision model.
  It answers questions written in plain language about an image, and returns a probability for every possible answer.

Both models were run on the same images, with the board's power draw sampled throughout. The results are in one
self-contained HTML page, [`docs/index.html`](docs/index.html), with charts, a table view behind every chart, and light
and dark themes. Download it and open it in a browser, or publish it with GitHub Pages (Settings → Pages →
branch `main`, folder `/docs`). [`docs/report-data.json`](docs/report-data.json) holds every number the report shows.

Board: NVIDIA Jetson Orin Nano Super developer kit (7.25 GB shared memory), JetPack 7.2.2 / L4T R39.2.2, 25 W mode
with clocks locked unless stated. One run: 176 jobs, none failed, 8 December 2026.

## Key results

| | YOLO26 | D3 |
|---|---|---|
| Time per result (640 px, FP16) | 7.0 ms per frame (YOLO26n), 10.6 ms (s), 17.7 ms (m) | 1.04 s for 6 questions about a frame (d3-lite), 0.64 s (d3-edge) |
| Energy per result | 87 mJ per frame (YOLO26n) | 18.1 J per round of 6 answers (d3-lite) |
| Memory in use | about 0.2 GB | 4.2 GB (d3-edge) to 4.4 GB (d3-lite) |
| Mean AP, COCO val2017 (500 images) | 0.91 (YOLO26m) | 0.86 (d3-lite) |
| Mean AP, Open Images V7 (300 images) | 0.79 (YOLO26s) | 0.84 (d3-lite) |
| Mean AP, desk webcam (92 frames labelled by hand) | 0.95 (YOLO26s) | 0.91 (d3-edge) |
| Start-up to first result, files cached | under 1 s | 51 s (d3-edge), 109 s (d3-lite) |

Mean AP is over 10 everyday classes (person, phone, laptop, cup, bottle, chair, book, TV, keyboard, potted plant),
scored per image: is the object there or not. The report gives 95% intervals for every accuracy figure.

- **Both at once.** On the desk clip, with d3-lite running at the same time, YOLO26n keeps the camera's 30 frames/s.
  Its time from camera to result goes from 17.4 to 23.9 ms, and d3-lite's answers go from 1.07 to 1.33 s.
- **FP16.** FP16 engines run the YOLO network 1.5 to 2 times faster than FP32 at 640 px.
- **D3's fast kernels.** They make D3 1.6 times faster than plain PyTorch.
- **Power modes.** d3-lite needs 1.46 s at 15 W, 1.04 s at 25 W and 0.99 s at MAXN SUPER, and uses about 18 J per answer in each.
  At 25 W and above, the board's over-current alarms fire many times per second while D3 runs.

## What D3 can do that YOLO can't

YOLO answers one fixed question very fast: where are the objects of its 80 classes in this image? D3 answers a
question you write. That gives it abilities YOLO lacks, at a cost in speed, energy and memory.

**Only D3:**

1. **Recognise what YOLO was never trained on.** A question such as "Is there a whiteboard?", "Is the person wearing a
   headset?" or "Is there a cable on the floor?" is just text to D3. For YOLO, anything outside its 80 classes needs new
   data and retraining.
2. **Judge relations and actions, not just objects.** "Is someone holding a phone?" is not "is there a phone?": YOLO
   finds a phone wherever it lies, while D3 judges whether it is in someone's hand. On the desk clip the two agree on
   "phone" 90% of the time. "Is someone looking at the camera?" and "What is the person doing?" have no YOLO equivalent.
3. **Judge the whole scene.** "Where was this photo taken?" and "How well lit is the scene?" are about the image,
   not an object in it.
4. **Answer in the form that fits.** A question can be yes/no, multiple choice, or an ordered scale. What counts as "yes"
   can be spelt out ("only if the phone is in the hand"), and context can be given ("A frame from a live webcam.").
5. **Give a probability for every possible answer.** For a multiple-choice question it returns one per option, and for
   a yes/no question the probability of yes. YOLO gives a confidence per box, and only for its own classes. Both match
   reality similarly well: on COCO the calibration error is 0.03 for d3-lite and 0.03–0.05 for the YOLO models.
6. **Tend to hold up better on unfamiliar images.** On Open Images, which is new to both, d3-lite reaches a mean AP of
   0.84 (95%: 0.80–0.88) and the best YOLO 0.79 (0.74–0.84). The intervals overlap, so this is an indication rather
   than a proof. On COCO, YOLO's own training source, YOLO leads: 0.91 (0.89–0.93) to 0.86 (0.83–0.88).

**What it costs, and what YOLO still does better:**

- **Time:** 1.04 s for 6 questions (d3-lite), against 7.00 ms for a YOLO26n frame, about 150 times longer. Every extra
  question adds time, while YOLO answers all its classes in one pass.
- **Energy:** 18.1 J per round of answers against 87 mJ per frame, about 200 times as much.
- **Memory:** 4.40 GB against 0.21 GB of the 7.25 GB the board has. The 2.2-billion-parameter d3-nano does not fit at all.
- **No boxes:** D3 says whether something is there, not where it is, so it gives no positions and no tracking.
- **Counting:** for the number of people in a COCO image, YOLO26m is exact 89% of the time and d3-lite 86%.

**Use them together.** YOLO watches every frame for whether a person or a phone is there, and where. D3 answers the
richer questions about once a second: what the person is doing, whether they hold the phone, how well the scene is lit.
Both fit on the board at once, as the results above show.

## Limits and changes from the plan

- **d3-nano was left out.** Its weights load, but warming up ran the board out of memory even at one question per pass.
- **D3 at 960 px on COCO is not shown.** COCO images are at most 640 px wide and D3 never enlarges an image,
  so it gave exactly its 640 px answers.
- **Open Images has only 11 images that are verified to contain no cup.**
- **The desk webcam set is small.** It has 92 frames from one 2-minute clip at one desk, so the frames are correlated.
  Only person, phone, bottle and book appear in it.
- **PyTorch prints a warning about the GPU.** It doesn't officially support this GPU (compute capability 8.7), but it runs.
- **Over-current alarms were logged only from 70 minutes into this run (6.5 hours in all).** The report marks the
  earlier jobs "not logged". `bench.sh` now starts the logger (`host/oc-log.sh`) with every run.

## Running it

Everything runs in Docker on the Jetson. The images are `vision-bench:base` and `vision-bench:full`, and the GPU is
reached via CDI (`--device nvidia.com/gpu=all`). Every file stays in the checkout folder.

    sudo sh host/setup.sh       once: docker group, a sudo rule for nvpmodel / jetson_clocks / drop_caches,
                                and a copy of the current power mode and clocks
    ./bench.sh build            build the two images
    ./bench.sh studio           webcam page on port 8090: record the desk clip, label 100 frames
    ./bench.sh prepare          datasets, models and TensorRT engines (once; cached in cache/)
    ./bench.sh start [smoke]    run everything in the background (resumable), then write the report
    ./bench.sh status | log     progress, or follow the log
    ./bench.sh stop             stop a run (power mode and clocks are restored)
    ./bench.sh report           rebuild out/report-main.html from the results
    sudo sh host/cleanup.sh     undo everything, including this folder

`smoke` is a 20-minute version of every experiment. The full run took 6.5 hours.

`prepare` downloads the COCO and Open Images samples (seeded), the YOLO26 weights and the D3 models from Hugging Face.
If `$DEMO` (default `~/vision-demo`) holds `models/d3-lite` or `models/yolo26n.pt`, those copies are used instead.
The six questions D3 answers about each frame are in [`src/d3_questions.json`](src/d3_questions.json), and every other
parameter is in [`src/bench.toml`](src/bench.toml).

| Block | What runs |
|---|---|
| main (25 W, clocks locked) | Speed: YOLO26 n/s/m × 320–960 px × FP32/FP16, and batches of 4 and 8 for YOLO26n. D3 × 1–16 questions × 320–1280 px, questions per pass, fast kernels or plain PyTorch. Accuracy on COCO and Open Images. |
| coldstart | Process start to first result: file cache dropped, warm, and D3 with an empty kernel cache |
| power | Key settings at 15 W, 25 W and MAXN SUPER with locked clocks, and 25 W with normal clock scaling |
| webcam | Real-time replay of the desk clip; both models at once; accuracy on the labelled frames |

Energy, temperature and memory come from telemetry sampled around every job: board input power (INA3221 `VDD_IN`,
20 Hz), GPU load and clock, CPU load and clocks, temperatures, and available memory. Each speed setting runs 3 times in a
fresh process, and the report shows medians and the spread of the repeats.

    bench.sh                 every command
    docker/Dockerfile        the two images (pinned versions)
    host/                    setup.sh, cleanup.sh, oc-log.sh
    src/bench.toml           every parameter of the runs
    src/prepare.py           datasets, YOLO export and engines, D3 downloads
    src/run.py               the jobs of each block: cooldown, telemetry, resumable results
    src/yolo_runner.py       TensorRT YOLO
    src/d3_runner.py         D3 in process, through its own package code
    src/report.py, report_template.html, d3.min.js   the HTML report
    src/studio.py, studio.html                         recording and labelling pages
    docs/                    the report of the run above, and its numbers

## Not in this repository

The webcam clip, its frames and their labels, the raw per-job results, the model weights, the TensorRT engines and the
dataset images are not included. The report holds only numbers and charts derived from them.

## Licences

The code and the report in this repository are under the MIT licence: see [`LICENSE`](LICENSE).
The third-party parts keep their own licences:

- **D3.js** (`src/d3.min.js`, also inlined in the report): ISC licence, see `src/d3.LICENSE.txt`.
- **D3 models:** Apache-2.0.
- **YOLO26 and the `ultralytics` package:** AGPL-3.0.
- **COCO and Open Images:** each under its own terms.

None of the models or datasets is included.
