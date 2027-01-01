#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
rdk=/home/operator/colcon_ws/utils/flexiv_rdk
opts=(-std=c++17 -O2 -Wall -Wextra -Werror -I"$rdk/include" -pthread)
g++ "${opts[@]}" -DOFFLINE_FIXTURE session.cpp -o pick_fixture
# Each test owns an independent offline fixture process. Keep the real-time
# heartbeat and all trajectory durations intact while checking them in parallel.
python3 - <<'PY'
import concurrent.futures, sys, unittest
from test_guest import PickGuest
from test_local_cadence import LocalCadence

def check(test):
    result = unittest.TestResult()
    test.run(result)
    if not result.wasSuccessful() or result.testsRun != 1 or result.skipped:
        for _, detail in result.errors + result.failures:
            print(detail, file=sys.stderr, flush=True)
        print(test, "FAILED", flush=True)
        return False
    print(test, "ok", flush=True)
    return True

suite = list(unittest.defaultTestLoader.loadTestsFromTestCase(PickGuest))
suite.extend(unittest.defaultTestLoader.loadTestsFromTestCase(LocalCadence))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(check, suite))
print("Offline guest tests passed: %d/%d" % (sum(results),len(suite)), flush=True)
if not results or not all(results):
    sys.exit(1)
PY
g++ "${opts[@]}" -c session.cpp -o session.o
nm -uC session.o | grep 'flexiv::Robot::'
g++ session.o "$rdk/lib/libFlexivRdk.x86_64-linux-gnu.a" -pthread -o pick.new
mv -f pick.new pick
