#!/bin/bash
# Invoked by tools/rizon_vm.py on the local Ubuntu guest. No automatic retries.
set -eo pipefail
fail() { echo "$*" >&2; exit 1; }
[[ $# == 1 && $(hostname) == holosync-guest ]] || fail "Unexpected VM or arguments"
mode=$1
case "$mode" in network|fixture|read-once|check-freedrive|record-tcp|fixture-tcp) ;; *) fail "Unknown mode" ;; esac
if [[ $mode == read-once || $mode == check-freedrive || $mode == record-tcp ]]; then
    exec 9> /home/operator/holosync_ws/rizon-session.lock
    flock -n 9 || fail "Rizon session already running"
fi
if [[ $mode != fixture && $mode != fixture-tcp ]]; then
    target=198.51.100.100
    route=$(ip -4 route get "$target" | head -n 1)
    echo "$route"
    read -r peer dev nic src local_ip _ <<<"$route"
    [[ $peer == "$target" && $dev == dev && $src == src && $local_ip == 198.51.100.* ]] ||
        fail "No direct controller route"
    [[ $(cat "/sys/class/net/$nic/address") == 02:00:00:00:00:11 ]] || fail "Unexpected LAN NIC"
    ping -n -I "$nic" -c 3 -W 1 "$target" || fail "Controller did not answer ping"
    neighbor=$(ip neigh show "$target" dev "$nic")
    echo "$neighbor"
    [[ $neighbor == *"lladdr 02:00:00:00:00:12 "* ]] || fail "Unexpected controller MAC"
    if [[ $mode == network ]]; then exit 0; fi
fi
export ROS_LOCALHOST_ONLY=1
source /opt/ros/foxy/setup.bash
source /home/operator/holosync_ws/install/local_setup.bash
reader=/home/operator/holosync_ws/install/holosync_rizon_state/lib/holosync_rizon_state/read_state
case "$mode" in
    fixture) exec timeout -k 3s 20s "$reader" --fixture --once ;;
    fixture-tcp) exec timeout -k 3s 20s "$reader" --fixture --tcp-pairs --samples 20 ;;
    record-tcp) exec timeout -k 3s 20s "$reader" --connect --robot-ip "$target" --local-ip "$local_ip" --tcp-pairs --samples 20 ;;
    read-once) exec timeout -k 3s 20s "$reader" --connect --robot-ip "$target" --local-ip "$local_ip" --once ;;
    check-freedrive) exec timeout -k 3s 20s "$reader" --connect --robot-ip "$target" --local-ip "$local_ip" --inspect --samples 10 ;;
    *) fail "Invalid mode" ;;
esac
