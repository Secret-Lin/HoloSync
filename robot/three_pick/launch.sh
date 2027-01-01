#!/bin/bash
set -euo pipefail
cd /home/operator/holosync_ws/three_pick
[[ $# == 1 || ( $# == 2 && ${2:-} == --enable ) ]] || exit 2
[[ $(hostname) == holosync-guest ]] || exit 2
kind=$1
shift
case "$kind" in
    stack9-persistent) set -- --stack9-persistent "$@" ;;
    camera-stack-batch) set -- --camera-stack-batch "$@" ;;
    camera-stack-batch-fixture)
        if [[ $# == 1 ]]; then exec ./pick_fixture enable-park --camera-stack-batch --enable; fi
        exec ./pick_fixture park --camera-stack-batch ;;
    camera-stack) set -- --camera-stack "$@" ;;
    camera-stack-fixture)
        if [[ $# == 1 ]]; then exec ./pick_fixture enable-park --camera-stack --enable; fi
        exec ./pick_fixture park --camera-stack ;;
    park-via-home) set -- --park-via-home "$@" ;;
    park-via-home-fixture)
        if [[ $# == 1 ]]; then exec ./pick_fixture enable-park-via-home --park-via-home --enable; fi
        exec ./pick_fixture park-via-home --park-via-home ;;
    park-only) set -- --park-only "$@" ;;
    park-only-fixture)
        if [[ $# == 1 ]]; then exec ./pick_fixture enable-park --park-only --enable; fi
        exec ./pick_fixture park --park-only ;;
    stack9-home) set -- --stack9-home "$@" ;;
    station-home) set -- --station-home "$@" ;;
    station-start) set -- --station-start "$@" ;;
    recover-home) [[ $# == 0 ]] || exit 2; set -- --recover-home ;;
    work-entry) [[ $# == 0 ]] || exit 2; set -- --work-entry ;;
    home-first) set -- --home-first "$@" ;;
    home-first-fixture) [[ $# == 0 ]] || exit 2; exec ./pick_fixture home-first --home-first ;;
    keyboard-fixture)
        if [[ $# == 1 ]]; then exec ./pick_fixture enable-keyboard --keyboard --enable; fi
        exec ./pick_fixture keyboard --keyboard ;;
    keyboard) set -- --keyboard "$@" ;;
    inward-fixture)
        if [[ $# == 1 ]]; then exec ./pick_fixture enable-inward --inward --enable; fi
        exec ./pick_fixture inward --inward ;;
    inward) set -- --inward "$@" ;;
    fixture-offset) [[ $# == 0 ]] || exit 2; exec ./pick_fixture switch-offset ;;
    fixture-transient) [[ $# == 0 ]] || exit 2; exec ./pick_fixture switch-transient ;;
    fixture)
        if [[ $# == 1 ]]; then exec ./pick_fixture enable-transition --enable; fi
        exec ./pick_fixture normal ;;
    live) ;;
    *) exit 2 ;;
esac
exec 9> /home/operator/holosync_ws/rizon-session.lock
flock -n 9 || { echo "PK ERROR another_session"; exit 2; }
bash ../freedrive/check_rizon.sh network </dev/null >&2
read -r peer dev nic src addr _ < <(ip -4 route get 198.51.100.100)
[[ $peer == 198.51.100.100 && $dev == dev && $src == src && $addr == 198.51.100.* ]]
[[ $(cat "/sys/class/net/$nic/address") == 02:00:00:00:00:11 ]]
exec ./pick "$addr" "$@"
