#!/bin/sh
# One-time host setup for the YOLO vs D3 benchmark.   Run:  sudo sh ~/vision-bench/host/setup.sh
# Everything it changes is listed here and undone by:        sudo sh ~/vision-bench/host/cleanup.sh
set -eu
U="${SUDO_USER:?run this with sudo}"
D="$(cd "$(dirname "$0")" && pwd)"

# 1. Docker access for $U (takes effect in new SSH sessions). Removed again by cleanup.sh.
if id -nG "$U" | grep -qw docker; then touch "$D/.docker-group-existed"; else usermod -aG docker "$U"; fi
docker images -q | wc -l > "$D/.docker-images-before"

# 2. Three commands the benchmark may run as root without a password, for the length of the experiment:
#    switch power mode, lock/restore clocks, drop the file cache (for cold-start timing).
cat > /etc/sudoers.d/vision-bench <<RULES
$U ALL=(root) NOPASSWD: /usr/sbin/nvpmodel, /usr/bin/jetson_clocks, /usr/sbin/sysctl -w vm.drop_caches\=3
RULES
chmod 0440 /etc/sudoers.d/vision-bench
visudo -cf /etc/sudoers.d/vision-bench >/dev/null

# 3. Remember the current power mode and clocks, so cleanup.sh puts them back exactly.
nvpmodel -q | tail -1 > "$D/power-mode.orig"
jetson_clocks --store "$D/l4t_dfs.conf" >/dev/null
echo "vision-bench host setup done for $U (power mode $(cat "$D/power-mode.orig") saved)."
