#!/bin/bash
# Keep stdin available for the bidirectional session. No automatic retries.
set -eo pipefail
cd /home/operator/holosync_ws/freedrive
[[ $(hostname) == holosync-guest ]]
telemetry=()
case "$1" in
    fixture) exec ./freedrive_fixture normal ;;
    calibrate-fixture) [[ $# == 1 ]] || exit 2; exec ./freedrive_fixture normal --calibrate ;;
    calibrate) telemetry=(--calibrate); shift ;;
    grip-fixture) [[ $# == 1 ]] || exit 2; exec ./freedrive_fixture normal --grip ;;
    grip-live) telemetry=(--grip); shift ;;
    io-fixture) [[ $# == 1 ]] || exit 2; exec ./freedrive_fixture normal --io-only ;;
    io-live) [[ $# == 1 ]] || exit 2; telemetry=(--io-only); shift ;;
    live) shift ;;
    *) exit 2 ;;
esac
[[ $# == 0 || ( $# == 1 && $1 == --enable ) ]] || exit 2
exec 9> /home/operator/holosync_ws/rizon-session.lock
flock -n 9 || { echo "Rizon session already running"; exit 2; }
bash ./check_rizon.sh network </dev/null
read -r peer dev nic src addr _ < <(ip -4 route get 198.51.100.100)
[[ $peer == 198.51.100.100 && $dev == dev && $src == src && $addr == 198.51.100.* ]]
[[ $(cat "/sys/class/net/$nic/address") == 02:00:00:00:00:11 ]]
exec ./freedrive "$addr" "${telemetry[@]}" "$@"
