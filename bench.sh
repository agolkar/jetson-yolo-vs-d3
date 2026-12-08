#!/usr/bin/env bash
# YOLO vs D3 benchmark on the Jetson. Every step runs in Docker; all files stay in this folder.
#   ./bench.sh build             build the images (vision-bench:base, vision-bench:full)
#   ./bench.sh studio [stop]     webcam studio on port 8090: record the desk clip, label frames
#   ./bench.sh prepare           datasets, models and TensorRT engines (cached in cache/)
#   ./bench.sh start [smoke]     run the experiments in the background (resumable), then write the report
#   ./bench.sh run [smoke]       the same in the foreground
#   ./bench.sh status            progress of a run          ./bench.sh log    follow its log
#   ./bench.sh stop              stop a run (clocks and power mode are restored)
#   ./bench.sh report [smoke]    rebuild out/report.html from the results
#   ./bench.sh shell             a shell in the benchmark container
# Undo everything: sudo sh host/cleanup.sh
set -u
cd "$(dirname "$0")" || exit 1
B=$PWD
# Optional local copies of d3-lite and yolo26n.pt (otherwise prepare downloads them), and of the questions file.
DEMO=${DEMO:-$HOME/vision-demo}
QUESTIONS=${QUESTIONS:-$DEMO/d3_questions.json}; [ -f "$QUESTIONS" ] || QUESTIONS=$B/src/d3_questions.json
LOCAL=(-v "$QUESTIONS:/work/models/d3_questions.json:ro")
[ -f "$DEMO/models/d3-lite/d3_runtime.py" ] && LOCAL+=(-v "$DEMO/models/d3-lite:/work/models/d3-lite:ro")
[ -f "$DEMO/models/yolo26n.pt" ] && LOCAL+=(-v "$DEMO/models/yolo26n.pt:/work/models/yolo26n.pt:ro")
VIDEO_GID=$(getent group video | cut -d: -f3)
RENDER_GID=$(getent group render | cut -d: -f3)

log() { echo "[$(date '+%F %T')] $*"; }

dock() {  # dock <image> [docker args...] -- <command...>
  local img=$1; shift
  local args=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do args+=("$1"); shift; done
  shift
  docker run --rm --label vision-bench --network host -w /work \
    --user "$(id -u):$(id -g)" --group-add "$VIDEO_GID" --group-add "$RENDER_GID" \
    -e HOME=/work/cache/home -e HF_HOME=/work/cache/hf -e TRITON_CACHE_DIR=/work/cache/triton \
    -e YOLO_CONFIG_DIR=/work/cache/ultralytics -e CACHE=/work/cache -e RESULTS=/work/results -e OUT=/work/out \
    -e PYTHONDONTWRITEBYTECODE=1 -e L4T="$(head -1 /etc/nv_tegra_release | sed 's/^# //')" -e BOARD="$(tr -d '\0' < /proc/device-tree/model)" \
    -v "$B/src:/work/src:ro" -v "$B/cache:/work/cache" -v "$B/results:/work/results" -v "$B/out:/work/out" \
    "${LOCAL[@]}" -v /etc/localtime:/etc/localtime:ro \
    "${args[@]}" "vision-bench:$img" "$@"
}
gpu() { dock full --device nvidia.com/gpu=all "$@"; }

mode_id() { awk -v n="$1" '/< POWER_MODEL ID=/ { if ($0 ~ "NAME=" n " >") { sub(/.*ID=/, ""); sub(/ .*/, ""); print } }' /etc/nvpmodel.conf; }
set_mode() { sudo -n nvpmodel -m "$(mode_id "$1")" < /dev/null > /dev/null && log "power mode $1"; }
lock_clocks() { sudo -n jetson_clocks && log "clocks locked at the maximum of the mode"; }
restore_power() {
  sudo -n nvpmodel -m "$(cat host/power-mode.orig 2>/dev/null || echo 1)" < /dev/null > /dev/null
  [ -f host/l4t_dfs.conf ] && sudo -n jetson_clocks --restore host/l4t_dfs.conf
  log "power mode and clocks restored"
}

demo_was_running=0
pause_demo() {
  if [ -x "$DEMO/demo.sh" ] && "$DEMO/demo.sh" status | grep -q "running (pid"; then
    demo_was_running=1; "$DEMO/demo.sh" stop; log "dashboard stopped for the benchmark"
  fi
}
resume_demo() { [ $demo_was_running = 1 ] && "$DEMO/demo.sh" start > /dev/null && log "dashboard restarted"; }

run_all() {
  local run=${1:-main}
  mkdir -p "results/$run"
  echo $$ > "results/$run/.pid"
  trap 'restore_power; resume_demo; rm -f "results/'"$run"'/.pid"' EXIT
  trap 'exit 130' INT TERM
  pause_demo
  sh host/oc-log.sh "$run" &   # over-current alarm counters, every 2 s, until the run ends
  # The studio stays up for labelling: it only serves pages, and opens the camera solely when asked to.

  log "== block main: 25W, clocks locked"
  set_mode 25W && lock_clocks
  gpu -- python src/run.py --run "$run" --block main --power 25W --clocks locked || return 1

  log "== block coldstart: file cache dropped before each cold start"
  for job in $(gpu -- python src/run.py --run "$run" --block coldstart --list); do
    case "$job" in *-files-cold*) sudo -n sysctl -w vm.drop_caches=3 > /dev/null ;; esac
    gpu -- python src/run.py --run "$run" --block coldstart --power 25W --clocks locked --only "$job" || return 1
  done

  log "== block power: each mode with locked clocks, then 25W with normal clock scaling"
  for m in $(gpu -- python src/run.py --run "$run" --block power --modes); do
    set_mode "$m" && lock_clocks
    gpu -- python src/run.py --run "$run" --block power --power "$m" --clocks locked || return 1
  done
  set_mode 25W && sudo -n jetson_clocks --restore host/l4t_dfs.conf
  gpu -- python src/run.py --run "$run" --block power --power 25W --clocks dvfs || return 1

  log "== block webcam: replay of the desk clip, both models at once, accuracy on the labelled frames"
  set_mode 25W && lock_clocks
  gpu -- python src/run.py --run "$run" --block webcam --power 25W --clocks locked || return 1

  restore_power
  log "== report"
  dock full -- python src/report.py --run "$run" && log "report: $B/out/report-$run.html"
}

# Everything runs from main(), parsed in full before it starts: editing this file during a run is safe.
main() {
  case "${1:-}" in
    build)
      (cd docker && docker build -t vision-bench:base --target base . && docker build -t vision-bench:full --target full .) ;;
    studio)
      docker rm -f vision-bench-studio > /dev/null 2>&1
      if [ "${2:-}" != stop ]; then
        pause_demo
        dock base -d --name vision-bench-studio --device /dev/video0 -- python src/studio.py > /dev/null \
          || exit 1
        for ip in $(hostname -I); do case "$ip" in 192.168.*|10.*|100.*) echo "studio: http://$ip:8090" ;; esac; done
      fi ;;
    prepare)
      shift; gpu -- python src/prepare.py "$@" ;;
    run)
      run_all "${2:-main}" ;;
    start)
      run=${2:-main}; mkdir -p "results/$run"
      setsid nohup "$0" run "$run" >> "results/$run/bench.log" 2>&1 < /dev/null &
      echo "started run '$run' (pid $!): ./bench.sh status, ./bench.sh log" ;;
    stop)
      run=${2:-main}
      if [ -f "results/$run/.pid" ]; then
        kill "$(cat "results/$run/.pid")"
        docker ps --filter label=vision-bench --format '{{.Names}}' | grep -vx vision-bench-studio | xargs -r docker stop -t 5 > /dev/null
        echo "stopping run '$run'"
      else echo "no run '$run' in progress"; fi ;;
    status)
      run=${2:-main}
      [ -f "results/$run/.pid" ] && kill -0 "$(cat "results/$run/.pid")" 2> /dev/null && echo "run '$run': running" \
        || echo "run '$run': not running"
      cat "results/$run/progress.txt" 2> /dev/null; tail -3 "results/$run/bench.log" 2> /dev/null ;;
    log)
      tail -f "results/${2:-main}/bench.log" ;;
    report)
      dock full -- python src/report.py --run "${2:-main}" ;;
    shell)
      gpu -it -- bash ;;
    *)
      sed -n '2,13p' "$0"; exit 1 ;;
  esac
}
main "$@"; exit $?
