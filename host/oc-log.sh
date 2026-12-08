#!/bin/sh
# Over-current events of the board (soctherm OC1-3), every 2 s, while a run is in progress: epoch oc1 oc2 oc3
run=${1:-main}
h=$(dirname "$(ls /sys/class/hwmon/hwmon*/oc1_event_cnt 2>/dev/null | head -1)")
[ -r "$h/oc1_event_cnt" ] || exit 0
while [ -f "results/$run/.pid" ]; do
  echo "$(date +%s) $(cat $h/oc1_event_cnt) $(cat $h/oc2_event_cnt) $(cat $h/oc3_event_cnt)"
  sleep 2
done >> "results/$run/oc-events.log"
