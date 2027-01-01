"""Windows route handshake against synthetic Ubuntu fixtures in /tmp only.

No installation, robot library linkage, device, installed binary or launcher.
The fixed set of test cases does not accept a user-supplied guest command.
"""
import base64
from collections import deque
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.install_three_pick import SOURCE, _snapshot
from tools.rizon_station_route import RouteOperator, poses
from tools.rizon_three_pick import run_session
from tools.rizon_vm import guest_address, ssh_command
from tools.verify_stack9_guest import CHECK


CASES = {
    "route-measured-214334": ("measured",False,False),
    "enable-route-measured-214334": ("measured",False,True),
    "route-recover-223058": ("home",False,False),
    "route-recover-223038": ("home",False,False),
    "route-recover-shift": ("home",False,False),
    "route-recover-force": ("home",False,False),
    "route-recover-joint": ("home",False,False),
    "route-park": ("home", False, False),
    "enable-route-park": ("home", False, True),
    "route-low-offset": ("low", False, False),
    "route-high": ("work", False, False),
    "work-entry": ("home", True, False),
    "route-work-transient": ("home", True, False),
    "route-work-persistent": ("home", True, False),
}


def fixture(ssh, payload, scenario):
    start, to_work, enable = CASES[scenario]
    recovery=scenario.startswith("route-recover-")
    args = ["./pick_fixture", "route-park" if scenario=="work-entry" else scenario,
            "--recover-home" if recovery else "--work-entry" if to_work else
            "--station-start" if start=="measured" else "--station-home"]
    if enable:
        args.append("--enable")
    # CHECK validates the pinned VM and checksums, and builds the fixture
    # with -DOFFLINE_FIXTURE. Its context manager deletes the temporary tree.
    task = ("import tempfile; tempfile.tempdir='/tmp'\n" + CHECK
            + f"    subprocess.run({args!r}, cwd=tmp, check=True)\n")
    digest = hashlib.sha256(payload).hexdigest()
    command = [*ssh, "python3 -I -c " + shlex.quote(task) + f" {digest} {len(payload)}"]
    events, states = [], []
    keys = deque("" if to_work else "START\r")
    ref = dict(kind="configured_tcp", position_in_flange=(0.,0.,.2), rotation_in_flange=(0.,0.,0.,1.))
    if recovery:
        from tools.rizon_recover_home import RecoveryOperator
        op=RecoveryOperator(events.append,states.append)
    else:
        op = RouteOperator(ref, poses(), events.append, states.append, to_work=to_work,
                           allow_enable=enable, authorized=to_work, scope="stack", initial=start=="measured")
    trace=[]
    op.record_trace=trace.append
    popen = subprocess.Popen

    def start_fixture(argv, **kwargs):
        if argv != command:
            raise ValueError("Only the isolated route fixture may be started")
        proc = popen(argv, **kwargs)
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except OSError:
            proc.stdin.close()
            proc.wait(timeout=10)
            raise
        return proc

    def key():
        return keys.popleft() if keys and op.prompt else ""

    print(f"Testing {scenario} on synthetic fixture", flush=True)
    with TemporaryDirectory() as tmp, patch.object(subprocess, "Popen", start_fixture):
        op.wrench_path = Path(tmp)/"wrench.jsonl"
        result = run_session(command, op, lambda _: None, key, events.append)
    if scenario=="route-work-persistent":
        if (result["complete"] or result["status"]!="STOP_CONFIRMED" or op.received or op.start_confirmed
                or not any("PK ERROR route_start_mismatch" in line for line in events)
                or not trace or trace[-1].get("event")!="SWITCH_SAMPLE"):
            raise RuntimeError(f"Persistent mismatch did not stop before work entry: {events[-12:]}")
        print("PASS persistent offset rejected before motion",flush=True)
        return
    if recovery:
        if scenario in ("route-recover-force","route-recover-joint"):
            reason="wrench_limit" if scenario.endswith("force") else "recovery_joint_mismatch"
            if (op.verified(result) or result["complete"] or op.finished
                    or not any("PK ERROR "+reason in line for line in events)):
                raise RuntimeError(f"Recovery fault not rejected: {events[-12:]}")
            print(f"PASS {scenario} rejected | {result['status']}",flush=True)
            return
        # test_guest checks the fixture-only IO counter on raw stdout.
        # The Windows protocol discards non-diagnostic lines after STOP.
        if (not op.verified(result) or [k for k,_ in op.steps]!=["CENTER","TURN","LOCK"]
                or len(op.terminal_samples)!=7):
            raise RuntimeError(f"Unverified recovery: {result['stop_reason']} {events[-12:]}")
    idle=start=="home" and not to_work and not recovery
    if (not result["complete"] or result["status"] != "STOP_CONFIRMED" or not op.authorized
            or op.origin != start or result["start_confirmed"]==idle or keys
            or result["enable_confirmed"] != enable or not result.get("home_joint_sample")
            or op.finished != len(op.steps) or not trace):
        raise RuntimeError(f"{scenario} failed: {result['stop_reason']} {events[-12:]}")
    log = result["wrench_log"]
    if not log["samples"] or any(log[k] for k in ("errors","dropped","missing_ids","queue_overflow")):
        raise RuntimeError(f"{scenario} missing wrench measurements: {log}")
    names = [kind for kind,_ in op.steps]
    reports = result["guest_rate_reports"]
    if idle:
        if (names or reports or result["mode_switch_ms"] is not None or not op.idle_receipt
                or op.idle_receipt["final_seq"]!=result["home_joint_sample"]["seq"]
                or op.idle_receipt["stable_frames"]!=7 or op.idle_receipt["stable_span_s"]<.15):
            raise RuntimeError("Stationary Home verification failed")
        print(f"PASS {scenario} VERIFY_HOME no mode change, {result['status']}",flush=True)
        return
    if (not names or names[-1]!="LOCK" or result["start_checks"]!=3
            or sum(s.get("phase")=="ROUTE_SETTLING" for s in states)!=7):
        raise RuntimeError("Missing stable route start or terminal LOCK")
    if start=="measured" and (names!=["VIA_WORK","ACROSS","TURN","TURN","TURN","DOWN","LOCK"]
                               or op.entry_checks["locked"]["min_stack_clearance_mm"]<=3.):
        raise RuntimeError(f"Incorrect measured-start route: {names}")
    if (len(reports) != len(names)-1 or
            sum("clock=guest_5ms" in r for r in reports) != sum(s in ("UP","VIA_WORK","ACROSS","DOWN","CENTER") for s in names)):
        raise RuntimeError(f"Unexpected guest interpolation: {reports}")
    print(f"PASS {scenario} | {' '.join(names)} | {result['status']} | wrench={log['samples']}",flush=True)


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This check takes no arguments")
    sources = _snapshot(SOURCE)
    payload = json.dumps({k:base64.b64encode(sources[k]).decode("ascii")
                          for k in ("session.cpp","fixture.hpp","test_guest.py","test_local_cadence.py")}).encode()
    print("Temporary fixture SHA256", hashlib.sha256(payload).hexdigest(), flush=True)
    ssh = ssh_command(guest_address())
    for scenario in CASES:
        fixture(ssh, payload, scenario)
    print(f"Passed {len(CASES)} temporary Windows/Ubuntu fixture checks",flush=True)


if __name__ == "__main__":
    main()
