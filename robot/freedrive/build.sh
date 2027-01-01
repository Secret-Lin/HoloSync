#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
rdk=/home/operator/colcon_ws/utils/flexiv_rdk
opts=(-std=c++17 -Wall -Wextra -Werror -I"$rdk/include" -pthread)
g++ "${opts[@]}" -DOFFLINE_FIXTURE session.cpp -o freedrive_fixture
python3 test_guest.py -v
g++ "${opts[@]}" -c session.cpp -o session.o
nm -uC session.o | grep 'flexiv::Robot::'
g++ session.o "$rdk/lib/libFlexivRdk.x86_64-linux-gnu.a" -pthread -o freedrive.new
mv -f freedrive.new freedrive
