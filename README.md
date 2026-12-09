# YOLO26 vs D3 and d1 on a Jetson Orin Nano Super

A benchmark of two kinds of vision model on the same small board:

- **YOLO26** (Ultralytics; n, s and m sizes) is an object detector. It finds the objects of its 80 COCO classes
  and returns a box and a confidence for each. Here it runs as TensorRT engines.
- **D3** ([Decision 3.0](https://huggingface.co/vllm-sr/d3-lite) from vLLM Semantic Router; d3-edge and d3-lite) is a decision model.
  It answers questions written in plain language about an image, and returns a probability for every possible answer.
- **d1** ([d1-2B](https://huggingface.co/LiquidAI/d1-2B) from Liquid AI) is a decision model too. It answers the same
  questions, reads all of a frame's questions in one pass, and can also return boxes for what a question names.

All of them were run on the same images, with the board's power draw sampled throughout. The results are in one
self-contained HTML page, [`docs/index.html`](docs/index.html), with charts, a table view behind every chart, and light
and dark themes. Download it and open it in a browser, or publish it with GitHub Pages (Settings → Pages →
branch `main`, folder `/docs`). [`docs/report-data.json`](docs/report-data.json) holds every number the report shows.

Board: NVIDIA Jetson Orin Nano Super developer kit (7.25 GB shared memory), JetPack 7.2.2 / L4T R39.2.2, 25 W mode
with clocks locked unless stated. One run of 207 jobs: 176 on 8 December 2026, and d1-2B's 31 added to the same run on
9 December. None failed in the end; five d1 jobs were repeated (see [Limits](#limits-and-changes-from-the-plan)).

## Key results

| | YOLO26 | D3 | d1 |
|---|---|---|---|
| Time per result (640 px, FP16) | 7.0 ms per frame (YOLO26n), 10.6 ms (s), 17.7 ms (m) | 1.04 s for 6 questions about a frame (d3-lite), 0.64 s (d3-edge) | 0.40 s for the same 6 questions (d1-2B), 0.33 s with `torch.compile` |
| Energy per result | 87 mJ per frame (YOLO26n) | 18.1 J per round of 6 answers (d3-lite) | 7.2 J per round of 6 answers |
| Memory in use | about 0.2 GB | 4.2 GB (d3-edge) to 4.4 GB (d3-lite) | 4.3 GB |
| Mean AP, COCO val2017 (500 images) | 0.91 (YOLO26m) | 0.86 (d3-lite) | 0.91 |
| Mean AP, Open Images V7 (300 images) | 0.79 (YOLO26s) | 0.84 (d3-lite) | 0.85 (960 px) |
| Mean AP, desk webcam (92 frames labelled by hand) | 0.95 (YOLO26s) | 0.91 (d3-edge) | 0.91 (960 px) |
| Start-up to first result, files cached | under 1 s | 44 s (d3-edge), 86 s (d3-lite) | 55 s |

Mean AP is over 10 everyday classes (person, phone, laptop, cup, bottle, chair, book, TV, keyboard, potted plant),
scored per image: is the object there or not. The report gives 95% intervals for every accuracy figure.

- **Both at once.** On the desk clip, with d3-lite running at the same time, YOLO26n keeps the camera's 30 frames/s.
  Its time from camera to result goes from 17.4 to 23.9 ms, and d3-lite's answers go from 1.07 to 1.33 s. With d1-2B
  instead, YOLO's goes to 24.0 ms and d1's answers from 0.43 to 0.53 s.
- **FP16.** FP16 engines run the YOLO network 1.5 to 2 times faster than FP32 at 640 px.
- **D3's fast kernels.** They make D3 1.6 times faster than plain PyTorch.
- **Power modes.** d3-lite needs 1.46 s at 15 W, 1.04 s at 25 W and 0.99 s at MAXN SUPER, and uses about 18 J per answer in each.
  d1-2B needs 0.56 s, 0.40 s and 0.38 s, and about 7.2 J in each.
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

### d1-2B against D3

d1 can do everything listed under "Only D3", with the same questions, and it can also return boxes.

- **Faster, on less energy.** The dashboard's 6 questions take 0.40 s at 640 px, against 1.04 s for d3-lite and 0.64 s
  for d3-edge: 2.6 times faster than d3-lite, at 7.2 J per round against 18.1 J. With `torch.compile` they take 0.33 s,
  after 3.6 minutes of compiling at start-up. A YOLO26n frame is still about 57 times faster and needs 1/83 of the energy.
- **All the questions in one pass.** d1 reads the image and every question together: 1 question takes 0.28 s and 16 take
  0.50 s, about 14 ms per extra question. The image size costs more: 0.27 s at 320 px, 0.66 s at 960 px, 1.03 s at 1280 px.
- **Boxes.** A boxes question returns boxes for whatever it names, like a detector for anything you can describe. Adding
  "Every person." to the dashboard's questions takes the answer from 0.40 s to 0.55 s. This benchmark times the boxes but
  does not score them against labels.
- **At least as accurate.** Mean AP on COCO is 0.91 (95%: 0.89–0.93), level with YOLO26m (0.91, 0.89–0.93) and above
  d3-lite (0.86, 0.83–0.88). On Open Images it is 0.85 (0.81–0.89) at 960 px, against 0.84 for d3-lite and 0.79 for the
  best YOLO; on the desk frames 0.91 (0.84–0.97), against 0.91 for d3-edge and 0.95 for YOLO26s. Counting people in a
  COCO image (0, 1, 2, 3 or more), d1-2B is exact 92% of the time, YOLO26m 89% and d3-lite 86%. Its probabilities are
  about as well calibrated: an error of 0.05 on COCO, against 0.03 for d3-lite.
- **The same memory.** It uses 4.3 GB, against 4.4 GB for d3-lite, so it fits next to YOLO but not next to D3.
  On the desk clip next to YOLO26n, d1's time from camera to answer goes from 0.43 s to 0.53 s (2.4 answers per
  second alone, 1.9 with YOLO), and YOLO's from 17.4 ms to 24.0 ms, as with d3-lite. YOLO kept the camera's 30 frames/s
  in one of the two runs; in the other, a 9 s stall of the SSD (see Limits) cost it 290 frames. On "is there a person"
  d1 agrees with YOLO on 99.7% of its answers, and on "phone" on 87% (d3-lite: 100% and 90%).
- **Start-up.** 55 s from process start to the first answer with the files cached, 115 s after a reboot; d3-edge takes
  44 s and 82 s, d3-lite 86 s and 93 s.

d1 is under the LFM Open License v1.0, which licenses commercial use only to organisations with less than US$10 million
annual revenue. D3 is under Apache-2.0.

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
- **The board's SSD sometimes stalled reads for up to 30 s.** Its signal that a read had finished got lost now and then,
  and the kernel picked the result up only at its next look or at its 30 s timeout (it logged 141 "NVMe timeout,
  completion polled" messages over the two days). This matters only for what reads from disk while it is timed:
  - **Start-up times** are the fastest of the runs (the report's table gives the slowest too). Averaged, as in the first
    version of this report, they included stalls: d3-lite with the files cached seemed slower than with them cold.
  - **The desk-clip replay** reads frames from the recorded clip. D3's and YOLO's replays showed no stalls, but d1's did
    twice in each run when it ran alone, so d1's replay now reads the whole clip (507 MB) into the file cache before the
    timed part, and all four d1 replays were repeated with that. Alone, d1 then ran without stalls. Next to YOLO there is
    too little memory left to keep the whole clip cached, and one of the two runs still stalled once, for 9 s. That cost
    YOLO 290 frames and lowered d1's answers per second in that run; the latencies, which are medians, hardly move.
  - Speed and accuracy runs work on images already in memory, and their repeats agree closely.
- **`torch.compile` brings d1 close to the memory limit.** One of the three compiled d1 runs ran the board down to 197 MB
  of free memory while compiling, and the runner's 200 MB floor stopped it; repeated, it passed. Without compiling, d1
  leaves about 0.75 GB free.

## Running it

Everything runs in Docker on the Jetson. The images are `vision-bench:base`, `vision-bench:full` and `vision-bench:d1`,
and the GPU is reached via CDI (`--device nvidia.com/gpu=all`). Every file stays in the checkout folder. d1's code needs
Transformers 5.19 and D3's is pinned to 5.17, so d1's jobs run in their own image, which differs only in Transformers.

    sudo sh host/setup.sh       once: docker group, a sudo rule for nvpmodel / jetson_clocks / drop_caches,
                                and a copy of the current power mode and clocks
    ./bench.sh build            build the three images
    ./bench.sh studio           webcam page on port 8090: record the desk clip, label 100 frames
    ./bench.sh prepare          datasets, models and TensorRT engines (once; cached in cache/)
    ./bench.sh probe-d1         load d1-2B once: does it fit in memory, and how fast is it
    ./bench.sh start [smoke]    run everything in the background (resumable), then write the report
    ./bench.sh status | log     progress, or follow the log
    ./bench.sh stop             stop a run (power mode and clocks are restored)
    ./bench.sh report           rebuild out/report-main.html from the results
    sudo sh host/cleanup.sh     undo everything, including this folder

`smoke` is a 20-minute version of every experiment. The full run took 6.5 hours.

Runs resume where they stopped. To add d1 to a finished run: `./bench.sh build`, `./bench.sh prepare d1`,
`./bench.sh probe-d1`, then `./bench.sh start`; only the d1 jobs run, and the report is rebuilt with all three.

`prepare` downloads the COCO and Open Images samples (seeded), the YOLO26 weights and the D3 and d1 models from Hugging
Face, each at a pinned revision.
If `$DEMO` (default `~/vision-demo`) holds `models/d3-lite` or `models/yolo26n.pt`, those copies are used instead.
The six questions D3 and d1 answer about each frame are in [`src/d3_questions.json`](src/d3_questions.json), and every other
parameter is in [`src/bench.toml`](src/bench.toml).

| Block | What runs |
|---|---|
| main (25 W, clocks locked) | Speed: YOLO26 n/s/m × 320–960 px × FP32/FP16, and batches of 4 and 8 for YOLO26n. D3 × 1–16 questions × 320–1280 px, questions per pass, fast kernels or plain PyTorch. d1-2B × 1–16 questions × 320–1280 px, with a boxes question, eager or `torch.compile`. Accuracy on COCO and Open Images. |
| coldstart | Process start to first result: file cache dropped, warm, and D3 and d1 with an empty kernel cache |
| power | Key settings at 15 W, 25 W and MAXN SUPER with locked clocks, and 25 W with normal clock scaling |
| webcam | Real-time replay of the desk clip; YOLO with D3 at once, and YOLO with d1; accuracy on the labelled frames |

Energy, temperature and memory come from telemetry sampled around every job: board input power (INA3221 `VDD_IN`,
20 Hz), GPU load and clock, CPU load and clocks, temperatures, and available memory. Each speed setting runs 3 times in a
fresh process, and the report shows medians and the spread of the repeats.

    bench.sh                 every command
    docker/Dockerfile        the three images (pinned versions)
    host/                    setup.sh, cleanup.sh, oc-log.sh
    src/bench.toml           every parameter of the runs
    src/prepare.py           datasets, YOLO export and engines, D3 and d1 downloads
    src/run.py               the jobs of each block: cooldown, telemetry, resumable results
    src/yolo_runner.py       TensorRT YOLO
    src/d3_runner.py         D3 in process, through its own package code
    src/d1_runner.py         d1 in process, through its own model code (Transformers, trust_remote_code)
    src/d1_probe.py          one d1 load: memory and speed, with a memory watchdog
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
- **d1 models:** LFM Open License v1.0, which licenses commercial use only to organisations with less than US$10 million
  annual revenue.
- **YOLO26 and the `ultralytics` package:** AGPL-3.0.
- **COCO and Open Images:** each under its own terms.

None of the models or datasets is included.
