#!/bin/sh
# Undo everything of the YOLO vs D3 benchmark.   Run:  sudo sh ~/vision-bench/host/cleanup.sh
# Copy the report off the Jetson first: this deletes ~/vision-bench, the benchmark's Docker image and its cache.
set -u
U="${SUDO_USER:?run this with sudo}"
D="$(cd "$(dirname "$0")" && pwd)"
B="$(dirname "$D")"

# Power mode and clocks as they were before the benchmark.
[ -f "$D/l4t_dfs.conf" ] && jetson_clocks --restore "$D/l4t_dfs.conf"
nvpmodel -m "$(cat "$D/power-mode.orig" 2>/dev/null || echo 1)" < /dev/null

# Containers, image and build cache of the benchmark.
docker ps -aq --filter label=vision-bench | xargs -r docker rm -f
docker images -q --filter label=vision-bench | sort -u | xargs -r docker rmi -f
if [ "$(cat "$D/.docker-images-before" 2>/dev/null || echo 1)" = "0" ]; then
  docker system prune -af >/dev/null   # Docker held nothing before the benchmark: remove the leftover cache too
else
  echo "Docker held other images before: left its build cache alone (docker builder prune to clear it)."
fi

# Sudo rule and Docker group membership added by setup.sh.
rm -f /etc/sudoers.d/vision-bench
[ -f "$D/.docker-group-existed" ] || gpasswd -d "$U" docker >/dev/null

rm -rf "$B"
echo "vision-bench removed: power mode $(nvpmodel -q | head -1 | sed 's/.*: //'), sudo rule and Docker access reverted."
