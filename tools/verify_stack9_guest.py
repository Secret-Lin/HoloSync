"""Temporary Linux-only Stack9 fixture checks. No installation or robot transport."""
import argparse
import base64
import hashlib
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

if __package__:
    from .install_three_pick import SOURCE, _snapshot
    from .rizon_vm import guest_address, ssh_command
else:
    from install_three_pick import SOURCE, _snapshot
    from rizon_vm import guest_address, ssh_command


# The only executable built here uses fixture.hpp, with no RDK client.
# Check the device-specific types with -fsyntax-only, never link the SDK.
CHECK = r"""
import base64, hashlib, json, os, pwd, socket, subprocess, sys, tempfile
from pathlib import Path
if socket.gethostname() != 'holosync-guest' or pwd.getpwuid(os.geteuid()).pw_name != 'operator':
    raise SystemExit("Unexpected VM identity")
size = int(sys.argv[2])
if not 0 < size < 4*1024*1024:
    raise SystemExit("Invalid fixture size")
payload = sys.stdin.buffer.read(size)
if hashlib.sha256(payload).hexdigest()!=sys.argv[1]:
    raise SystemExit("Unexpected fixture payload")
files = json.loads(payload)
names = ('session.cpp','fixture.hpp','test_guest.py','test_local_cadence.py')
if set(files)!=set(names):
    raise SystemExit("Unexpected fixture files")
with tempfile.TemporaryDirectory(prefix='holosync-fixture-') as tmp:
    for name in names:
        (Path(tmp)/name).write_bytes(base64.b64decode(files[name],validate=True))
    def run(cmd):
        subprocess.run(cmd, cwd=tmp, check=True, stdin=subprocess.DEVNULL,
                       env=dict(PATH="/usr/bin:/bin", LC_ALL="C", PYTHONDONTWRITEBYTECODE="1"))
    cpp = ['/usr/bin/g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-pthread',
           '-I/home/operator/colcon_ws/utils/flexiv_rdk/include']
    run(cpp+['-fsyntax-only','session.cpp'])
    run(cpp+['-DOFFLINE_FIXTURE','session.cpp','-o','pick_fixture'])
"""

SUITE = """
import concurrent.futures, unittest
from test_guest import PickGuest
from test_local_cadence import LocalCadence
def check(test):
    r = unittest.TestResult()
    test.run(r)
    ok = r.wasSuccessful() and r.testsRun == 1 and not r.skipped
    print(test, 'ok' if ok else 'FAILED',flush=True)
    for _,detail in r.errors+r.failures:
        print(detail,flush=True)
    return ok
tests=list(unittest.defaultTestLoader.loadTestsFromTestCase(PickGuest))
tests.extend(unittest.defaultTestLoader.loadTestsFromTestCase(LocalCadence))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    results=list(pool.map(check,tests))
print('Offline guest fixture passed: %d/%d' % (sum(results),len(results)),flush=True)
if not results or not all(results):
    raise SystemExit(1)
"""


async def _replay_cohorts(cfg, publish, *, cohort_stream, fusion_after):
    """Load the isolated scene/IPC/logger path at 30 Hz using archived fusion output."""
    import asyncio
    import time
    with Path(cfg["replay_file"]).open(encoding="utf8") as stream:
        next_frame = time.monotonic()
        for line in stream:
            row = json.loads(line)
            await asyncio.sleep(max(0., next_frame-time.monotonic()))
            stamp = time.monotonic()
            next_frame = max(next_frame+1/30, stamp)
            tracks = [dict(t, last_seen=stamp, world_position=[x/1000 for x in t["xyz_mm"]])
                      for t in row["tracks"]]
            publish(dict(scene_fresh=True, observed_at_s=stamp, tracks=tracks,
                         world_context=dict(frame_id=row["frame_id"], units="m",
                                            transform_available=True, calibration_id=row["calibration_id"])))


def timing(command, payload, *, s2=False):
    """Measure an archived transfer over the Windows/VM link, without an RDK client."""
    from collections import deque
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    sys.path.insert(0,str(SOURCE.parents[1]))
    from holosync.rizon_stack9_motion import Action, Transfer
    from holosync.spatial import RigidTransform
    from tools.rizon_keyboard import KeyboardTrial
    from tools.rizon_stack9_session import BatchStackOperator
    from tools.rizon_three_pick import run_session

    root = SOURCE.parents[1]/"artifacts/rgb_stack9"
    folder = root/("pick_20261215_185212_074796/resume_02" if s2 else "pick_20261215_163139_996672")
    move = "move_01_S2_red" if s2 else "move_01_S1_blue"
    path = json.loads((folder/move/"planned.json").read_text("utf8"))["path"]
    overhead = RigidTransform(**path["overhead_home"])
    # The VM fixture starts at its own parked height. Exclude that first
    # positioning leg from both sides of the timing comparison.
    start = RigidTransform((.6985918879508972,-.04050702229142189,.10345160961151123),overhead.rotation)
    transfer = Transfer("fixture",path["color"],path["site"],path["layer"],start,overhead,path["transit_tcp_height_m"],
                        tuple(Action(**a) for a in path["actions"]))
    events, keys = [], deque("START\r")
    trial = KeyboardTrial(dict(robot_serial="Rizon 4-EXAMPLE",position_mm=[0,0,200],rotation_xyzw=[0,0,0,1]))
    op = BatchStackOperator(trial, transfer, lambda:True, events.append, lambda row:None,
                            advance=lambda:"complete")
    # Give the fixed offline program its source before the ordinary stdio
    # handshake. Never reuse an installed guest or invoke a launcher.
    popen = subprocess.Popen
    def temporary_fixture(argv, **kwargs):
        proc = popen(argv, **kwargs)
        proc.stdin.write(payload)
        proc.stdin.flush()
        return proc
    replayed = 0
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        if s2:
            from tools import rizon_stack9 as cli
            cfg = dict(replay_file=str(folder.parent/"tracks.jsonl"),
                       frontend={"mode":"rgb_multiview"}, fusion={"scene_max_age_s":.75})
            stack.enter_context(patch.object(cli,"observe",_replay_cohorts))
            feed = stack.enter_context(cli.CameraFeed(cfg,cli.load_layout(cli.LAYOUT),
                                      cohort_log=Path(tmp)/"camera-status.log",isolated=True))
        stack.enter_context(patch.object(subprocess,"Popen",temporary_fixture))
        op.wrench_path = Path(tmp)/"synthetic-wrench.jsonl"
        result = run_session(command,op,lambda _:None,lambda:keys.popleft() if keys and op.prompt else "",
                             events.append)
        if s2:
            if not feed.camera_alive() or feed.scene.total < 100:
                raise RuntimeError(f"Offline vision replay failed: {feed.failure}")
            replayed = feed.scene.total
    if not result["complete"] or result["status"]!="STOP_CONFIRMED":
        raise RuntimeError(str(events[-10:]))
    def summary(lines):
        rows = [dict(s.split("=") for s in line.split()[2:]) for line in lines if line.startswith("PK RATE ")]
        if len(rows)!=8 or rows[0]["op"]!="STACK_UP":
            raise ValueError("Missing profile timing")
        rows=rows[1:]
        def total(key):
            return sum(float(r[key]) for r in rows)
        return dict(planned_s=total("planned_s"),sends_s=total("seconds"),
                    hz=(total("sends")-len(rows))/total("seconds"),
                    max_step_mm=max(float(r["max_step_mm"]) for r in rows),segments=rows)
    info = dict(offline=True,robot_connected=False,simulated=summary(result["guest_rate_reports"]))
    if s2:
        info.update(archived_failure="S2 red above_source movement_timeout",
                    synthetic_timing_replayed_cohorts=replayed,
                    scope="IPC/log load only. Camera decisions are stubbed. No live vision or motion.")
    else:
        info.update(compared_legs=7,archived=summary((folder/"motion-console.log").read_text("utf8").splitlines()))
    print(json.dumps(info,indent=2))
    return 0


S3_GREEN = "pick_20261217_201153_107827"
S4_RELEASE = "pick_20261218_165337_669440"
S4_RESTART = "pick_20261218_165436_934845"


def _v13_replay(transfer, station_task):
    """Rebase the old fixture's overhead leg, retaining each recorded low endpoint."""
    from dataclasses import replace
    from tools.rizon_station_route import poses
    current = poses(stack9=True)
    legacy = poses(stack9=True, legacy_stack9=True)
    home = current.home if station_task else current.work
    # Some recorded station tasks still started at the work XY. Keep their
    # poses at the cube unchanged and substitute the direct observation Home.
    if (transfer.home != transfer.overhead_home or not any(
            math.dist(transfer.home.position, p.position) < 1.e-8 for p in (legacy.home,legacy.work))):
        raise ValueError("Unexpected archived Stack9 Home")
    dz = home.position[2] - transfer.home.position[2]
    def rebase(action):
        if action.name in ("raise_at_home","return_overhead"):
            return replace(action,position_base_m=home.position)
        if action.command in ("STACK_UP","STACK_ACROSS"):
            x,y,z = action.position_base_m
            return replace(action,position_base_m=(x,y,z+dz))
        return action
    return replace(transfer,home=home,overhead_home=home,
                   actions=tuple(map(rebase,transfer.actions)),
                   transit_tcp_height_m=transfer.transit_tcp_height_m+dz)


def _shift_s3_lock(z):
    from tools.rizon_station_route import poses
    return z+poses(stack9=True).home.position[2]-poses(stack9=True,legacy_stack9=True).home.position[2]


def _check_s3_return(archive, transfer, events, result):
    """Compare the split command with the real S3 lock and the nominal observation Home."""
    from holosync.spatial import RigidTransform
    from tools.rizon_home_first import angle, near

    def pose(values):
        return RigidTransform(values[:3], values[3:])

    def one(records, event):
        row, = [r for r in records if r["event"] == event]
        return row

    recorded = list(map(json.loads, (archive.parent/"station_01/work/startup_poses.jsonl")
                        .read_text("utf8").splitlines()))
    original = pose(one(recorded, "LOCKED")["tcp_m_xyzw"])
    home = transfer.home
    locked = pose(one(events, "LOCKED")["tcp_m_xyzw"])
    # Precision here is for deterministic fixture commands, not live acceptance.
    shift = _shift_s3_lock(original.position[2])
    shifted = RigidTransform((*original.position[:2],shift),original.rotation)
    if not near(locked, shifted, 1e-8, 1e-5) or not .126 < angle(locked, home) < .127:
        raise RuntimeError("S3 fixture must start with the archived nonzero LOCKED offset")
    withdraw = next(a.position_base_m for a in transfer.actions if a.name=="withdraw")
    start = RigidTransform(withdraw, locked.rotation)
    length = math.dist(start.position, home.position)
    from tools.rizon_station_route import poses
    old_home = poses(stack9=True,legacy_stack9=True).home
    if not .596 < length < .597 or not near(pose(one(recorded, "JOIN_HOME")["command_tcp_m_xyzw"]),
                                            RigidTransform(old_home.position,locked.rotation), 1e-8, 1e-5):
        raise RuntimeError("Expected the original S3 split return with its uncorrected final attitude")
    # The shortest-arc halfway quaternion is the normalized sum in one hemisphere.
    sign = 1 if sum(a*b for a,b in zip(locked.rotation,home.rotation))>=0 else -1
    mid = RigidTransform(tuple((a+b)/2 for a,b in zip(start.position,home.position)),
                         tuple(a+sign*b for a,b in zip(locked.rotation,home.rotation)))
    overhead = [r for r in events if r["event"]=="TASK_OVERHEAD"]
    halfway, joined = one(events,"TASK_MIDPOINT"), one(events,"JOIN_HOME")
    if len(overhead)!=4 or not overhead[-1]["seq"] < halfway["seq"] < joined["seq"]:
        raise RuntimeError("S3 split must follow withdrawal and precede the final Home handover")
    for row, target in ((overhead[-1],start),(halfway,mid),(joined,home)):
        for field in ("command_tcp_m_xyzw","tcp_m_xyzw"):
            if not near(pose(row[field]),target,1e-8,1e-5):
                raise RuntimeError(f"S3 {row['event']} {field} differs from the split return profile")
    landed = pose(result["station_home_sample"]["tcp_base_m_xyzw"])
    if not near(pose(result["return_command_m_xyzw"]),home,1e-8,1e-5) or not near(landed,home,1e-8,1e-5):
        raise RuntimeError("S3 fixture failed to end at nominal Home XYZ and orientation")
    return dict(return_mm=length*1000, leg_mm=[length*500]*2, locked_error_deg=angle(locked,home),
                midpoint_error_deg=angle(pose(halfway["command_tcp_m_xyzw"]),home),
                final_error_deg=angle(landed,home), final_error_mm=math.dist(landed.position,home.position)*1000,
                lock_z_shift_mm=1000*(shift-original.position[2]),
                feedback="ideal fixture with archived lock offset at V13 height")


def _station_task(folder, home, transfer, wire, simulated_clear, archive):
    """Replay a fixed archived transfer against the offline fixture."""
    import math
    from holosync.spatial import RigidTransform
    from tools import rizon_station_route as route, rizon_stack9_session as session, stack9_link as link
    from tools.rizon_inward import check_pose

    station = route.poses(stack9=True)
    place = next(a.position_base_m for a in transfer.actions if a.name=="lower_to_support")
    # A single unchanging geometric reference at station Home cannot cover this task.
    mode_s1=archive.parent.name=="pick_20261217_183417_828980"
    s3_return=archive.parent.name==S3_GREEN
    if archive.parent.name==S4_RELEASE:
        snap=json.loads((archive.parent/"station_01/work/motion-result.json").read_text("utf8"))["controller_status_before_stop"]
        if ((transfer.site,transfer.color,transfer.layer)!=("S4","red",1)
                or snap["reason"]!="not_operational" or snap["motion_seq"]!=0
                or snap["jaw_last_command"]!="OPEN" or snap["last_started_action_index"]!=9
                or snap["read_phase"]!="after_exchange" or snap["seq"]!=5007
                or snap["guard"]["operational"] is not False or snap["status"]["operational"] is not True
                or math.dist(snap["goal_tcp_base_m_xyzw"][:3],place)>1.e-6):
            raise ValueError("Unexpected archived release boundary")
    elif s3_return:
        if (transfer.site,transfer.color,transfer.layer)!=("S3","green",2):
            raise ValueError("Expected the S3 green return incident")
    elif mode_s1:
        if (transfer.site,transfer.color,transfer.layer)!=("S1","green",2):
            raise ValueError("Expected the S1 green placement incident")
        original=json.loads((archive.parent/"station_01/work/motion-result.json").read_text("utf8"))
        snap=original["controller_status_before_stop"]
        if (snap["reason"]!="unexpected_robot_mode" or snap["guard"]["mode"]!="UNKNOWN"
                or snap["host_context"]["action_name"]!="lower_to_support"
                or math.dist(snap["goal_tcp_base_m_xyzw"][:3],place)>1.e-6
                or not .076<=snap["feedback"]["tcp_base_m_xyzw"][2]<=.081):
            raise ValueError("Expected archived UNKNOWN in the S1 descent window")
    elif archive.name=="move_01_S4_green":
        if (transfer.site,transfer.color,transfer.layer)!=("S4","green",2):
            raise ValueError("Expected the archived S4 incident")
    elif (transfer.site,transfer.color,transfer.layer)!=(archive.name.split("_")[2],"red",1) or not (
            math.dist(station.home.position,place)>.600 and math.dist(station.work.position,place)<.600):
        raise ValueError("Expected an archived transfer across the two 600 mm references")
    callbacks, samples = [], []

    def commit(path, index, at_work):
        link.require_stopped()
        if callbacks or wire.number!=(2 if wire.open_at_home else 1) or path!=transfer or index!=1 or at_work:
            raise RuntimeError("Expected one stopped Home decision before the task")
        callbacks.append("commit")
        return simulated_clear()

    def verify(checkpoint):
        if not callbacks or callbacks[-1]=="advance":
            raise RuntimeError(f"Check outside the committed task: {checkpoint}")
        if checkpoint in ("power","above_source") and not samples:
            raise RuntimeError("Missing measured work joint seed")
        callbacks.append(checkpoint)
        return simulated_clear()

    def verify_sample(sample, pose, angle):
        tcp = sample["tcp_base_m_xyzw"]
        if len(sample["q_rad"])!=7 or not all(map(math.isfinite,sample["q_rad"])):
            raise RuntimeError("Missing measured joint vector")
        check_pose(RigidTransform(tcp[:3],tcp[3:]),pose,2.,angle,"Unexpected joint sample reference")

    def observe(sample):
        verify_sample(sample,station.home,.25)
        if samples and (sample["seq"]<=samples[-1]["seq"] or sample["guest_ns"]<=samples[-1]["guest_ns"]):
            raise RuntimeError("Out-of-order work joint sample")
        samples.append(sample)

    def advance():
        link.require_stopped()
        if wire.number!=(3 if wire.open_at_home else 2) or callbacks[-1]!="down_to_source":
            raise RuntimeError("Placement confirmation before completed Home return")
        callbacks.append("advance")
        return "complete"

    result=session.execute_stack_batch(transfer,folder=folder,home_receipt=home,commit_task=commit,
                verify_startup=lambda:verify("startup"), verify_scene=lambda:verify("power"),
                verify_approach=lambda:verify("above_source"),verify_descent=lambda:verify("down_to_source"),
                on_home_sample=observe,new_work_session=lambda:callbacks.append("new_work"),advance=advance)
    log=(folder/"station_01/work/motion-console.log").read_text("utf8").splitlines()
    if not result.get("complete") or result.get("status")!="STOP_CONFIRMED":
        raise RuntimeError(f"{transfer.site} station task failed: {result.get('stop_reason')} {log[-12:]}")
    if (callbacks[0]!="commit" or callbacks.count("new_work")!=1 or "startup" not in callbacks
            or [c for c in callbacks if c not in ("startup","new_work")]!=[
                "commit","power","above_source","down_to_source","advance"]):
        raise RuntimeError(f"Unexpected station task checks: {callbacks}")
    work, parked=result["home_joint_sample"],result["station_home_sample"]
    verify_sample(work,station.home,.25)
    verify_sample(parked,station.home,.25)
    if work["guest_ns"]>=parked["guest_ns"] or len(result["verified_placements"])!=1:
        raise RuntimeError("Expected distinct work and final Home feedback for one placement")
    changes=[i for i,line in enumerate(log) if line.startswith("PK SWITCH ")]
    stops=[i for i,line in enumerate(log) if line=="PK STOP_CONFIRMED"]
    done=[(i,line.split()[3]) for i,line in enumerate(log) if line.startswith("PK DONE ")]
    joins=[(i,kind) for i,kind in done if kind in ("JOIN_WORK","JOIN_HOME")]
    if (log.count("PK FEATURE STATION_TASK_V2")!=1 or len(changes)!=1 or len(stops)!=1
            or [kind for _,kind in joins]!=["JOIN_WORK","JOIN_HOME"]
            or not changes[0]<joins[0][0]<joins[1][0]<stops[0]
            or [kind for i,kind in done if joins[0][0]<i<joins[1][0]]!=[a.command for a in transfer.actions]):
        raise RuntimeError(f"Expected one switch, one transfer and one stopped Home: {changes} {done} {stops}")
    if result["entry_steps"]!=["LOCK"] or result["return_steps"]!=["LOCK"]:
        raise RuntimeError("Unexpected extra motion in a station transfer")
    traces=(folder/"station_01/work/startup_poses.jsonl").read_text("utf8").splitlines()
    expected=0
    previous=transfer.home.position
    for act in transfer.actions:
        if act.position_base_m is not None:
            if act.command=="STACK_ACROSS" and math.dist(previous,act.position_base_m)>.590:
                expected+=1
            previous=act.position_base_m
    if sum(json.loads(row).get("event")=="TASK_MIDPOINT" for row in traces)!=expected:
        raise RuntimeError("Missing or extra direct-path midpoint")
    injected = archive.parent.name=="pick_20261217_163024_356717"
    events=list(map(json.loads,traces))
    injections=sum(row["injections"] for row in events if row.get("event")=="FIXTURE_TOOL_SAMPLES")
    rechecks=sum(row.get("event") in {"STATION_TOOL_VERIFIED","STACK_TOOL_RECHECK","STACK_TOOL_LIMIT"}
                 for row in events)
    if rechecks:
        raise RuntimeError("Repeated tool verification during station task")
    if injected:
        returns=[int(line.split()[2]) for line in log if line.startswith("REQUEST STACK_ACROSS ")]
        if len(returns)!=3 or injections<2:
            raise RuntimeError(f"Expected simulated S4 return mismatches, got {returns=} {injections=}")
    mode_stats={}
    if archive.parent.name==S4_RELEASE:
        review,=[e for e in events if e.get("event")=="STACK9_READY_RECHECK"]
        opened=[int(line.split()[2]) for line in log if line.startswith("REQUEST OPEN ")][-1]
        if (not review["recovered"] or review["ready_samples"]!=3 or review["read_phase"]!="after_exchange"
                or review["last_started_action_index"]!=9 or review["seq"]!=opened+6
                or not 0 < review["completed_guest_ns"]-review["guest_ns"] < 40_000_000):
            raise RuntimeError(f"Unverified release recheck {review} following OPEN {opened}")
        mode_stats.update(review=review,original_drop_seq=snap["seq"],simulated_after_open=review["seq"]-opened)
    if s3_return:
        mode_stats["s3_return"]=_check_s3_return(archive,transfer,events,result)
    if mode_s1:
        hits=[row for row in events if row.get("event")=="FIXTURE_S1_MODE_WINDOW"]
        if len(hits)!=1 or hits[0]["mode_reads"]!=0 or hits[0]["fault_reads"]<2:
            raise RuntimeError(f"Expected fault checks without mode polling in S1 descent: {hits}")
        mode_stats=dict(s1_window=hits[0],archived_trigger_z_mm=snap["feedback"]["tcp_base_m_xyzw"][2]*1000)
    return result,dict(midpoints=expected,archived_transfer=f"{archive.parent.name}/{archive.name}",**mode_stats,
                       synthetic_tool_mismatch=injected,tool_rechecks=rechecks,injected_tool_samples=injections,
                       entry=result["entry_steps"],return_route=result["return_steps"],
                       perception="simulated clear",mode_switches=len(changes),stop_receipts=len(stops),
                       joins=[kind for _,kind in joins],work_actions=len(transfer.actions),
                       work_samples=len(samples),placement_after_stop=True)


def verify_persistent(command, payload, *, via_work=False, station_task=False, from_park=False, direct_s4=False,
                      tool_recheck=False,mode_s1=False,s3_return=False,s4_release=False):
    """One Windows/Ubuntu pipe. Exercise one station task or the older S2 review and resume.

    The only program behind the pipe is the private OFFLINE_FIXTURE just built
    in CHECK. Camera success after the archived veto is simulated explicitly.
    """
    from collections import deque
    from contextlib import ExitStack, nullcontext
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    sys.path.insert(0,str(SOURCE.parents[1]))
    from holosync.rizon_stack9_motion import Transfer, Action
    from holosync.spatial import RigidTransform
    from tools import rizon_station_route as route, rizon_stack9_session as session, stack9_link as link
    incident=SOURCE.parents[1]/"artifacts/rgb_stack9"/(
                 "pick_20261216_214119_837393" if station_task else "pick_20261215_234704_016629")
    archive = (incident.parent/"pick_20261217_150049_710749/move_01_S1_red" if from_park
               else incident/"move_01_S2_red")
    if s4_release:
        archive=incident.parent/S4_RELEASE/"move_01_S4_red"
    elif s3_return:
        archive=incident.parent/S3_GREEN/"move_01_S3_green"
    elif mode_s1:
        archive=incident.parent/"pick_20261217_183417_828980/move_01_S1_green"
    elif tool_recheck:
        archive=incident.parent/"pick_20261217_163024_356717/move_01_S4_green"
    elif direct_s4:
        archive=incident.parent/"pick_20261217_154106_173173/move_01_S4_green"
    src=json.loads((archive/"planned.json").read_text("utf8"))["path"]
    if not station_task:
        checks=(incident/"station_01/work/camera-checks.jsonl").read_text("utf8").splitlines()
        conflict=json.loads(checks[-1])["observation"]
        if conflict["valid"] or not conflict["retry"] or "cube-000027" not in conflict["reason"]:
            raise ValueError("Missing original overhead observation")
    for name in ("home","overhead_home"):
        src[name]=RigidTransform(**src[name])
    src["actions"]=tuple(Action(**a) for a in src["actions"])
    transfer=_v13_replay(Transfer(**src),station_task)
    popen=subprocess.Popen
    def only_fixture(argv,**kwargs):
        if list(argv)!=["fixture",link.LAUNCH+"stack9-persistent --enable"]:
            raise ValueError("Unexpected fixture invocation")
        proc=popen(command,**kwargs)
        proc.stdin.write(payload)
        proc.stdin.flush()
        return proc
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        keys=deque("START\r")
        def key():
            log=folder/"home/console.log"
            if keys and log.exists() and "START + Enter" in log.read_text("utf8"):
                return keys.popleft()
            return ""
        with ExitStack() as s:
            from tools import stack9_station_task,stack9_home_open
            for module in (route,session,stack9_station_task,stack9_home_open):
                s.enter_context(patch.object(module,"console_keys",side_effect=lambda **kw:nullcontext(key)))
                s.enter_context(patch.object(module,"guest_address",return_value="offline"))
                s.enter_context(patch.object(module,"ssh_command",return_value=["fixture"]))
            s.enter_context(patch.object(session,"station_edit",side_effect=lambda *_:nullcontext()))
            calls=s.enter_context(patch.object(subprocess,"Popen",side_effect=only_fixture))
            s.enter_context(session.stack9_home_control(folder))
            open_at_home=mode_s1 or s3_return or s4_release
            wire=s.enter_context(link.batch_link(folder,allow_enable=True,single_nrt=station_task,open_at_home=open_at_home))
            home=route.run_route(folder/"home",allow_enable=True,scope="stack")
            if not home.get("complete") or home.get("origin")!=("home" if s3_return or s4_release else "measured"):
                raise RuntimeError(f"Station Home did not complete: {home}")
            brake=home.get("brake_tool_check")
            startup=(folder/"home/startup_poses.jsonl").read_text("utf8").splitlines()
            verified_tools=sum(json.loads(row).get("event")=="STATION_TOOL_VERIFIED" for row in startup)
            if verified_tools!=1 or not wire.tool_verified_at_start:
                raise RuntimeError("Missing or repeated tool verification at connection startup")
            if via_work and home["steps"]!=["UP","VIA_WORK","ACROSS","TURN","LOCK"]:
                raise RuntimeError(f"Missing the measured work crossing: {home['steps']}")
            if from_park and home["steps"]!=["UP","ACROSS","TURN","TURN","TURN","LOCK"]:
                raise RuntimeError(f"Unexpected first entry from parked tool: {home['steps']}")
            if s3_return or s4_release:
                if (home["steps"]!=["VERIFY_HOME"] or not home.get("idle_home_verification")
                        or home["enable_requested"] or home["mode_switch_ms"] is not None or keys):
                    raise RuntimeError("Expected idle Home with a single operator authorization")
                clearance=None  # No startup return movement in this fixture.
            else:
                if (not brake or brake["mismatches_before_ready"]!=(0 if via_work or from_park else 1)
                        or brake["mismatches_ready"]!=0 or not brake["last_tool_ok"] or not home["enable_confirmed"] or keys):
                    raise RuntimeError(f"Unverified brake transition: {brake}")
                clearance=home["entry_checks"]["locked"]["min_stack_clearance_mm"]
            session.bind_station_home(home,folder,transfer.home)
            def simulated_clear():
                return dict(valid=True,retry=False,reason="simulated clear scene")
            if station_task:
                result,detail=_station_task(folder,home,transfer,wire,simulated_clear,archive)
                expected=["station-start","station-open","station-task"] if open_at_home else ["station-start","station-task"]
                if open_at_home:
                    opening=json.loads((folder/"home_open/result.json").read_text("utf8"))
                    if (not opening["complete"] or opening["mode_switch_ms"] is not None
                            or opening["acknowledged"]!=["HOME_POWER","HOME_OPEN"]):
                        raise RuntimeError("Missing stopped Home opening")
                    detail.update(home_io=opening["acknowledged"],physical_open_verified=False)
            else:
                def replay():
                    return conflict if wire.number==3 else simulated_clear()
                options=dict(verify_scene=simulated_clear,advance=lambda:"complete",
                             verify_approach=simulated_clear,verify_descent=simulated_clear)
                hold=session.execute_stack_batch(transfer,folder=folder,home_receipt=home,verify_startup=replay,**options)
                if (not hold.get("clean_handoff_stop") or not hold.get("idle_review_confirmed")
                        or hold["start_confirmed"] or hold["acknowledged"]):
                    raise RuntimeError(f"Expected idle review: {hold}")
                link.require_stopped()
                session.release_to_operator(home,folder,transfer.home)
                attempt=folder/"resume_01"
                attempt.mkdir()
                with session.fresh_resume(attempt,transfer) as permit:
                    result=session.execute_stack_batch(transfer,folder=attempt,resume_key=permit,
                                                       verify_startup=simulated_clear,**options)
                detail=dict(idle_review_confirmed=True,synthetic_resume=True)
                expected=["station-start","work-entry","camera-stack-batch","camera-stack-batch","station-home"]
            if not result["complete"] or result["status"]!="STOP_CONFIRMED" or calls.call_count!=1:
                raise RuntimeError(f"Offline S2 transfer failed: {result}")
        events=[json.loads(line) for line in (folder/"rdk-link.jsonl").read_text().splitlines()]
        verified=[e["kind"] for e in events if e["event"]=="receipt" and e["verified"]]
        if (events[-1]["event"]!="closed" or not events[-1]["bye"] or verified!=expected
                or sum(e["event"]=="receipt" for e in events)!=len(expected)):
            raise RuntimeError("Invalid offline guest lifecycle")
        print(json.dumps(dict(offline_fixture=True,robot_connected=False,ssh_processes=calls.call_count,
                              segments=verified,measured_entry=home["steps"],min_stack_clearance_mm=clearance,
                              startup_tool_verifications=verified_tools,brake_tool_check=brake,
                              confirmed_return=True,clean_shutdown=True,**detail)),flush=True)
    return 0


_EXTRA_S1 = (("191935","355128"), ("192017","768315"))
_JOINT_START = "20261224_222945_056423_record-tcp.json"
_SETTLED_START = "20261224_230151_081300_record-tcp.json"
_SWITCH_STOP = "pick_20261224_232321_434547"
_PREFLIGHT_STOP = "pick_20261227_132118_448327"
_DRIFT_STOP = "pick_20261227_134300_775923"
_LIFT_STOP = "pick_20261227_135935_664672"


def _lift_recording():
    folder=SOURCE.parents[1]/"artifacts/rgb_stack9"/_LIFT_STOP/"home"
    rows=list(map(json.loads,(folder/"startup_poses.jsonl").read_text("utf8").splitlines()))
    before,=[s for s in rows if s["event"]=="PRE_SWITCH"]
    locked,=[s for s in rows if s["event"]=="LOCKED"]
    reads=[s for s in rows if s["event"]=="SWITCH_SAMPLE"]
    keys=("tcp_m_xyzw","flange_m_xyzw","q_rad")
    if (len(reads)!=20 or any(reads[-1][k]!=locked[k] for k in keys)
            or [s["seq"] for s in reads]!=[131+i//2 for i in range(20)]):
        raise ValueError("Unexpected 13:59 post-switch recording")
    return before,reads


def _lift_feedback():
    """Saved Windows feedback only. Never extend the measured record with fixture samples."""
    from holosync.home_recovery_geometry import check_vertical_exit_sample
    from holosync.spatial import RigidTransform
    folder=SOURCE.parents[1]/"artifacts/rgb_stack9"/_LIFT_STOP/"home"
    result=json.loads((folder/"result.json").read_text("utf8"))
    records=list(map(json.loads,(folder/"states.jsonl").read_text("utf8").splitlines()))
    route=[r for r in records if r.get("phase")=="ROUTE"]
    leg,=[r for r in records if r.get("phase")=="HOME_LEG"]
    _,reads=_lift_recording()
    if (result["complete"] or leg["seq"]!=145 or leg["kind"]!="UP" or
            result["reference"]["tcp_m_xyzw"]!=reads[-1]["tcp_m_xyzw"] or
            [r["seq"] for r in route]!=list(range(141,465)) or any(r["completed_steps"] for r in route)):
        raise ValueError("Unexpected 13:59 lift sequence")
    def pose(v):
        return RigidTransform(v[:3],v[3:])
    locked=pose(reads[-1]["tcp_m_xyzw"])
    metrics=[]
    for row in route:
        current=pose(row["tcp_base_m_xyzw"])
        sample={}
        check_vertical_exit_sample(locked,current,open_at_home=True,audit=sample)
        if sample["geometry"]!="surveyed_panel":
            raise ValueError("Expected surveyed separation at sequence "+str(row["seq"]))
        metrics.append(sample)
    return dict(archive=_LIFT_STOP,feedback="flange_tcp",count=len(metrics),
                motion_samples=sum(r["seq"]>leg["seq"] for r in route),last_seq=route[-1]["seq"],
                recorded_home_complete=False,recorded_stop=result["stop_reason"],
                up_mm=1000*(current.position[2]-locked.position[2]),
                max_xy_mm=max(a["xy_mm"] for a in metrics),
                min_mm={k:min(a[k] for a in metrics) for k in
                        ("finger_panel_mm","rigid_panel_mm","table_mm","rigid_stack_mm")})


def _lift_header(header):
    """Inject recorded station data only into the temporary Linux fixture.

    Start at PRE_SWITCH, preserve every NRT read, then hold the lock until
    approval. The subsequent responses are simulated, separate from the
    measured ROUTE playback in test_stack9_surveyed_station.
    """
    before,reads=_lift_recording()
    def vector(values,pose=False):
        if len(values)!=7 or not all(type(v) in (int,float) and math.isfinite(v) for v in values):
            raise ValueError("Invalid recorded 13:59 vector")
        if pose:
            if abs(math.hypot(*values[3:])-1.)>1.e-6:
                raise ValueError("Invalid recorded 13:59 quaternion")
            values=[*values[:3],values[6],*values[3:6]]
        return "{"+",".join(map(repr,values))+"}"
    samples=[]
    for row in [before,*reads]:
        fields=[vector(row["tcp_m_xyzw"],True),vector(row["flange_m_xyzw"],True),vector(row["q_rad"])]
        samples.append("{"+",".join(fields)+"}")
    marker=b"if (!commands && entry134300()) replay134300(s);"
    if header.count(marker)!=1:
        raise ValueError("Unexpected fixture insertion point")
    body="""
        if (!commands && scenario=="route-measured-135935") {
            struct Reading { Vec tcp, flange, joints; };
            static const Reading recorded[] = { %s };
            const auto& read=recorded[mode==flexiv::IDLE ? 0 : 1+std::min(19,activeSamples)];
            tcp=s.tcpPose=read.tcp;
            f=read.flange;
            s.q=read.joints;
        }
    """ % ",".join(samples)
    return header.replace(marker,marker+body.encode("ascii"))


def _recorded_joint_start(recording=_JOINT_START):
    """Take all three observations from the final controller read, before any fixture action."""
    from holosync.rizon_tcp import make_record
    from holosync.spatial import RigidTransform
    if recording not in (_JOINT_START,_SETTLED_START):
        raise ValueError("Unknown split-turn recording")
    path=SOURCE.parents[1]/"artifacts/rizon_sessions"/recording
    raw=json.loads(path.read_text("utf8"))
    if raw["tool_id"]!="gripper_v1":
        raise ValueError("Unexpected tool for measured split turn")
    record=make_record(raw["raw_output"],raw["tool_id"],fixture=False)
    if record["robot_serial"]!="Rizon 4-EXAMPLE":
        raise ValueError("Wrong robot for station Home fixture")
    if recording==_SETTLED_START and any(
            not {"operational=true","busy=false","fault=false","estop_released=true"}.issubset(s["raw_status"].split())
            for s in record["samples"]):
        raise ValueError("The 23:01 archive must contain enabled, idle readings")
    sample=record["samples"][-1]
    trailer=record["raw_output"].rsplit("\nTCP_PAIR ",1)[1].splitlines()
    stamp,=[int(s.split("=",1)[1]) for s in trailer if s.startswith("guest_read_time_ns=")]
    joints,=[json.loads(s.split("=",1)[1]) for s in trailer if s.startswith("q_rad=")]
    if stamp!=sample["guest_read_time_ns"] or len(joints)!=7 or not all(map(math.isfinite,joints)):
        raise ValueError("Invalid joint feedback for measured split turn")
    def pose(frame):
        value=RigidTransform(**sample[frame])
        return [*value.position,*value.rotation]
    return dict(tcp_m_xyzw=pose("T_base_tcp"),flange_m_xyzw=pose("T_base_flange"),q_rad=joints)


def _simulated_disabled_start(settled):
    """Mirror the fixture's synthetic initial attitude, never a recorded release.

    The two captures are independent. Their 1.018 degree separation exceeds
    the 1 degree in-session release limit. Use the earlier XYZ and turn its
    attitude 0.1 degree towards the later one for a bounded-shift control.
    """
    from holosync.spatial import RigidTransform
    from scipy.spatial.transform import Rotation

    earlier=_recorded_joint_start()["tcp_m_xyzw"]
    a=Rotation.from_quat(earlier[3:])
    b=Rotation.from_quat(settled["tcp_m_xyzw"][3:])
    delta=a.inv()*b
    rotation=a*Rotation.from_rotvec(delta.as_rotvec()*math.radians(.1)/delta.magnitude())
    tcp=RigidTransform(earlier[:3],rotation.as_quat())
    flange=tcp.compose(RigidTransform((0.,0.,-.2)))
    return dict(tcp_m_xyzw=[*tcp.position,*tcp.rotation],flange_m_xyzw=[*flange.position,*flange.rotation])


def _home_preflight(recording):
    archive=SOURCE.parents[1]/"artifacts/rgb_stack9"/recording/"home/startup_poses.jsonl"
    original,=[row for row in map(json.loads,archive.read_text("utf8").splitlines())
               if row["event"]=="ROUTE_PREFLIGHT"]
    return original


def _preflight_stop_pose():
    """13:21:18 stopped before START. Only the initial joint and pose packet was measured."""
    folder=SOURCE.parents[1]/"artifacts/rgb_stack9"/_PREFLIGHT_STOP/"home"
    result=json.loads((folder/"result.json").read_text("utf8"))
    first,=map(json.loads,(folder/"startup_poses.jsonl").read_text("utf8").splitlines())
    if (result["stop_reason"]!="PK ERROR entry_outside_overhead_envelope"
            or result["status"]!="NOT_STARTED" or result["completed_steps"]!=0
            or result["start_confirmed"] or result["enable_requested"] or result["mode_switch_ms"] is not None
            or first["event"]!="ROUTE_PREFLIGHT" or first["seq"]!=1
            or first["command_tcp_m_xyzw"] is not None or first["command_flange_m_xyzw"] is not None):
        raise ValueError("Unexpected 13:21 preflight archive")
    for key in ("q_rad","tcp_m_xyzw","flange_m_xyzw"):
        v=first[key]
        if (len(v)!=7 or not all(map(math.isfinite,v))
                or (key!="q_rad" and abs(math.hypot(*v[3:])-1)>1.e-6)):
            raise ValueError("Invalid 13:21 preflight "+key)
    return first


def _verify_preflight_replay(result,rows,legs,original,enable):
    """The guest starts with the archived packet and simulates zero release and NRT drift."""
    settled=[r for r in rows if r["event"]=="ROUTE_SETTLED"]
    before,=[r for r in rows if r["event"]=="PRE_SWITCH"]
    window=[r for r in rows if r["event"]=="SWITCH_SAMPLE"]
    locked,=[r for r in rows if r["event"]=="LOCKED"]
    send,=[r for r in rows if r["event"]=="FIXTURE_FIRST_SEND"]
    check=result["entry_checks"]
    approval=check["reviewed_start"]
    sample=check["settled_sample"]
    if (check["reviewed_posture"]!="live_measured" or sample["seq"]!=before["seq"]
            or not math.dist(sample["q_rad"],original["q_rad"])<=1.e-8
            or not math.dist(sample["tcp_base_m_xyzw"],original["tcp_m_xyzw"])<=1.e-8):
        raise RuntimeError("13:21 Home planning did not use fresh measured feedback")
    # The guest buffers pose records until stop. Compare guest monotonic
    # timestamps, not the order in which Windows received the trace lines.
    if (len(settled)!=int(enable) or (enable and (settled[0]["seq"]>=before["seq"]
            or "segments" in check["before_enable"])) or len(window)<20
            or window[0]["seq"]!=before["seq"]+1 or window[-1]["seq"]!=locked["seq"]
            or not before["guest_ns"]<window[0]["guest_ns"]<window[-1]["guest_ns"]<=locked["guest_ns"]
            or not locked["guest_ns"]<approval["guest_ns"]==legs[0]["guest_ns"]<send["guest_ns"]<legs[1]["guest_ns"]
            or send["io_writes"]!=0):
        raise RuntimeError("Unexpected 13:21 hold, approval or first command timing")
    for row in (next(r for r in rows if r["event"]=="ROUTE_PREFLIGHT"),*settled,before,*window,locked):
        for field in ("tcp_m_xyzw","flange_m_xyzw","q_rad"):
            if not math.dist(row[field],original[field])<=1.e-8:
                raise RuntimeError("Unexpected 13:21 pre-command "+field)
        if row["command_tcp_m_xyzw"] is not None or row["command_flange_m_xyzw"] is not None:
            raise RuntimeError("Unexpected 13:21 command during station hold")
    if not math.dist(check["arm_review"]["approved_flange_m_xyzw"],original["flange_m_xyzw"])<=1.e-8:
        raise RuntimeError("Unmatched flange on 13:21 Home approval")
    return dict(simulation_only=True,recorded_preflight_only=True,recorded_post_switch_q_available=False,
                reviewed_posture=check["reviewed_posture"],
                simulated_release_shift_mm=0. if enable else None,simulated_switch_shift_mm=0.,
                first_send_after_approval=True,io_writes_before_first_send=send["io_writes"],
                first_send_after_approval_ms=(send["guest_ns"]-approval["guest_ns"])/1.e6)


def _drift_stop_poses():
    """The archive ends at the before-read of the tenth pair. Never infer a physical recovery."""
    folder=SOURCE.parents[1]/"artifacts/rgb_stack9"/_DRIFT_STOP/"home"
    result=json.loads((folder/"result.json").read_text("utf8"))
    rows=list(map(json.loads,(folder/"startup_poses.jsonl").read_text("utf8").splitlines()))
    pre,=[r for r in rows if r["event"]=="ROUTE_PREFLIGHT"]
    before,=[r for r in rows if r["event"]=="PRE_SWITCH"]
    samples=[r for r in rows if r["event"]=="SWITCH_SAMPLE"]
    if (result["stop_reason"]!="PK ERROR entry_review_drift" or result["completed_steps"]!=0
            or result["reference"] is not None or not result["enable_confirmed"]
            or len(samples)!=19 or any(r["seq"]!=before["seq"]+1+i//2 for i,r in enumerate(samples))):
        raise ValueError("Unexpected 13:43 switch archive")
    exceeded=[[j+1 for j,(a,b) in enumerate(zip(samples[0]["q_rad"],row["q_rad"]))
               if abs(math.degrees(a-b))>.25] for row in samples]
    if any(exceeded[:-1]) or exceeded[-1]!=[1,3]:
        raise ValueError("Expected J1 and J3 to cross 0.25 degrees at pair 10")
    return pre,before,samples


def _verify_drift_replay(result,rows,states,legs,enable):
    pre,before,recorded=_drift_stop_poses()
    initial,=[r for r in rows if r["event"]=="ROUTE_PREFLIGHT"]
    switch,=[r for r in rows if r["event"]=="PRE_SWITCH"]
    window=[r for r in rows if r["event"]=="SWITCH_SAMPLE"]
    locked,=[r for r in rows if r["event"]=="LOCKED"]
    send,=[r for r in rows if r["event"]=="FIXTURE_FIRST_SEND"]
    reset,=[r for r in states if r.get("phase")=="WAIT_STABLE"]
    if (len(window)!=40 or reset["discarded_pairs"]!=9 or reset["seq"]!=switch["seq"]+10
            or result["settle_resets"]!=1 or result["settle_frames"]!=10
            or result["start_checks"]!=3 or locked["seq"]!=reset["seq"]+10
            or locked["seq"]!=window[-1]["seq"] or send["io_writes"]!=0
            or not window[-1]["guest_ns"]<=locked["guest_ns"]<legs[0]["guest_ns"]<send["guest_ns"]):
        raise RuntimeError("Unexpected reset, NRT lock or first send in 13:43 replay")
    for row,ref in [(initial,pre if enable else before),(switch,before),
                    *zip(window,recorded+[recorded[-1]]*(len(window)-len(recorded)))]:
        if any(not math.dist(row[k],ref[k])<=1.e-8 for k in ("tcp_m_xyzw","flange_m_xyzw","q_rad")):
            raise RuntimeError("Incorrect 13:43 replay pose at sequence "+str(row["seq"]))
        if row["command_tcp_m_xyzw"] is not None or row["command_flange_m_xyzw"] is not None:
            raise RuntimeError("Unexpected motion command during NRT settling")
    return dict(simulation_only=True,measured_switch_samples=len(recorded),synthetic_hold_after_last_read=True,
                discarded_pairs=reset["discarded_pairs"],settle_resets=result["settle_resets"],
                final_contiguous_pairs=result["settle_frames"],first_send_after_approval=True,
                stable_window_ms=(window[-1]["guest_ns"]-window[-20]["guest_ns"])/1e6)


def _switch_stop_poses():
    """Replay both actual TCP/flange pairs. No joint reading was saved after this switch."""
    folder=SOURCE.parents[1]/"artifacts/rgb_stack9"/_SWITCH_STOP/"home"
    result=json.loads((folder/"result.json").read_text("utf8"))
    before,after=[r for r in map(json.loads,(folder/"startup_poses.jsonl").read_text("utf8").splitlines())
                  if r["event"] in ("PRE_SWITCH","SWITCH_SAMPLE")]
    sample=result["entry_checks"]["settled_sample"]
    if (result.get("stop_reason")!="PK ERROR entry_reviewed_joint_mismatch"
            or result.get("status")!="STOP_CONFIRMED" or result["completed_steps"]!=0
            or result["enable_requested"] or before["event"]!="PRE_SWITCH"
            or after["event"]!="SWITCH_SAMPLE" or after.get("q_rad") is not None
            or sample["seq"]!=before["seq"] or after["seq"]!=before["seq"]+1
            or not sample["guest_ns"]<=before["guest_ns"]<after["guest_ns"]):
        raise ValueError("Unexpected 23:23 NRT switch archive")
    for pose in (before,after):
        for key in ("tcp_m_xyzw","flange_m_xyzw"):
            values=pose[key]
            if len(values)!=7 or not all(map(math.isfinite,values)) or abs(math.hypot(*values[3:])-1)>1.e-6:
                raise ValueError("Invalid archived switch pose")
    q=sample["q_rad"]
    if len(q)!=7 or not all(map(math.isfinite,q)):
        raise ValueError("Missing last recorded IDLE joint reading")
    # This single-axis perturbation is a test case, not an estimate of
    # what the physical controller reported in the missing joint frame.
    synthetic=list(q)
    synthetic[4]+=math.radians(.251)
    return dict(before,q_rad=q),dict(after,q_rad=synthetic)


def _verify_arm_receipt(result,rows,legs,expected):
    """Never accept the IDLE proof or an old joint vector for a post-NRT move."""
    check=result["entry_checks"]
    review=check["arm_review"]
    active=check["reviewed_start"]
    assessment=review["assessment"]
    locked,=[r for r in rows if r["event"]=="LOCKED"]
    seqs=[review[k] for k in ("locked_seq","submitted_seq","approved_seq")]
    if (review["verified"] is not True or assessment["verified"] is not True
            or not all(type(n) is int for n in seqs) or not 0<seqs[0]<seqs[1]<seqs[2]
            or seqs[0]!=locked["seq"] or seqs[0]!=result["reference"]["sample_seq"]
            or seqs[2]!=active["seq"] or not legs or legs[0]["seq"]!=seqs[2]
            or assessment["samples"]<2 or assessment["live_obstacles_checked"] is not False
            or assessment["person_checked"] is not False or assessment["motion_authorized"] is not False):
        raise RuntimeError("Incomplete or out-of-order NRT arm verification")
    for key in ("min_self_gap_mm","min_arm_tool_gap_mm","min_table_gap_mm","min_joint_margin_deg",
                "min_panel_stack_gap_mm","min_tool_stack_gap_mm"):
        if not math.isfinite(assessment[key]) or assessment[key]<=0.:
            raise RuntimeError("Invalid nominal arm verification margin: "+key)
    for row in (locked,result["reference"]):
        for field in ("tcp_m_xyzw","flange_m_xyzw","q_rad"):
            if not math.dist(row[field],expected[field])<=1.e-8:
                raise RuntimeError("Arm verification used the wrong locked "+field)
    if (not math.dist(active["q_rad"],expected["q_rad"])<=1.e-8
            or not math.dist(active["tcp_base_m_xyzw"],expected["tcp_m_xyzw"])<=1.e-8):
        raise RuntimeError("Unmatched joint state on first approved Home step")
    return dict(locked_seq=seqs[0],submitted_seq=seqs[1],approved_seq=seqs[2],
                verified=True,assessment=assessment)


def _home_segment_fixture(header, *, s4_restart=False):
    """Extend only the temporary offline header. Never edit installed or on-disk sources."""
    def rdk_pose(values):
        x,y,z,qx,qy,qz,qw=map(float,values)
        pose=(x,y,z,qw,qx,qy,qz)
        if not all(map(math.isfinite,pose)) or abs(math.hypot(*pose[3:])-1.)>1.e-6:
            raise ValueError("Invalid recorded start pose")
        return "{"+",".join(map(repr,pose))+"}"

    tcp,flange=[],[]
    starts=[(stamp,f"pick_20261217_{stamp}_{suffix}") for stamp,suffix in _EXTRA_S1]
    if s4_restart:
        starts=[("165436",S4_RESTART)]
    for stamp,recording in starts:
        original=_home_preflight(recording)
        scene=f'scenario=="route-measured-{stamp}"'
        tcp.append(f'if ({scene}) tcp={rdk_pose(original["tcp_m_xyzw"])};')
        flange.append(f'if (!commands && {scene}) f={rdk_pose(original["flange_m_xyzw"])};')
    for marker,lines in (
            (b'if (scenario=="route-measured-190242")',tcp),
            (b'if (!commands && scenario=="route-measured-190300-raised")',flange)):
        if header.count(marker)!=1:
            raise RuntimeError("Unexpected temporary Home fixture layout")
        indent=header.split(marker,1)[0].rsplit(b"\n",1)[-1]
        if indent.strip():
            raise RuntimeError("Expected separate fixture statements")
        header=header.replace(marker,(b"\n"+indent).join([line.encode("ascii") for line in lines]+[marker]))
    return header


def verify_measured_home(command, payload, recording, *, raised=False, enable=False):
    """Run the actual host preflight and a private offline controller, with no sensor bypass."""
    from collections import deque
    from contextlib import nullcontext
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    sys.path.insert(0,str(SOURCE.parents[1]))
    from tools import rizon_station_route as route, stack9_link as link
    from holosync.spatial import RigidTransform
    from holosync.home_recovery_geometry import prepare_model

    replay_switch=recording==_SWITCH_STOP
    replay_preflight=recording==_PREFLIGHT_STOP
    replay_drift=recording==_DRIFT_STOP
    split=recording in (_JOINT_START,_SETTLED_START,_SWITCH_STOP,_PREFLIGHT_STOP,_DRIFT_STOP,_LIFT_STOP)
    simulated_release=recording==_SETTLED_START and enable
    if recording==_LIFT_STOP:
        initial,reads=_lift_recording()
        original=reads[-1]
    elif replay_drift:
        disabled,before,reads=_drift_stop_poses()
        initial=disabled if enable else before
        original=reads[-1]
    elif replay_switch:
        if enable or raised:
            raise ValueError("The archived switch had no drive release or height change")
        initial,original=_switch_stop_poses()
    elif replay_preflight:
        if raised:
            raise ValueError("Replay the 13:21 measured height unchanged")
        initial=original=_preflight_stop_pose()
    else:
        original=_recorded_joint_start(recording) if split else _home_preflight(recording)
        initial=_simulated_disabled_start(original) if simulated_release else original
    from tools import stack9_home_open as opening
    shift=.060 if raised else 0.
    expected=list(original["tcp_m_xyzw"])
    expected[2]+=shift
    profile=route.poses(stack9=True)
    start=RigidTransform(expected[:3],expected[3:])
    plan=route.route(profile,start,False,measured=True,open_at_home=True)
    kinds=[k for k,_ in plan]
    expected_kinds=(["UP","ACROSS"]+["TURN"]*8+["LOCK"] if split else
                    ["UP","VIA_WORK","ACROSS","TURN","LOCK"])
    if kinds!=expected_kinds:
        raise ValueError(f"Unexpected measured Home route: {kinds}")
    distances=[math.dist(a.position,b.position) for a,b in
               zip([start]+[pt for _,pt in plan],[pt for _,pt in plan])]
    if split:
        total=route.angle(start,profile.home)
        turns=[route.angle(a[1],b[1]) for a,b in zip(plan[1:9],plan[2:10])]
        angle,lift,cross={_JOINT_START:(21.,.05037,.03559),
                          _SETTLED_START:(20.05816,.0511378,.0350579),
                          _SWITCH_STOP:(20.02886,.051368,.0348808),
                          _PREFLIGHT_STOP:(20.369302,.053432617,.032656269),
                          _LIFT_STOP:(20.569373,.05291992,.03140738),
                          _DRIFT_STOP:(20.608498,.052698988,.031575299)}[recording]
        if (abs(total-angle)>.01 or abs(distances[0]-lift)>.00001
                or abs(distances[1]-cross)>.00001 or max(distances[2:])>1.e-9
                or route.angle(start,plan[0][1])>1.e-5 or route.angle(start,plan[1][1])>1.e-5
                or max(turns)>2.95+1.e-6 or max(abs(sum(t)-total/2) for t in (turns[:4],turns[4:]))>1.e-5):
            raise ValueError("Expected vertical lift and traverse before two equal Home rotation groups")
    elif math.dist(start.position,profile.home.position)<=(.550 if recording==S4_RESTART else .600) or max(distances)>.550:
        raise ValueError("Expected a long Home entry with bounded individual legs")
    prepare_model()
    popen=subprocess.Popen
    def only_fixture(argv,**kwargs):
        if list(argv)!=["fixture",link.LAUNCH+"stack9-persistent"+(" --enable" if enable else "")]:
            raise ValueError("Unexpected offline invocation")
        proc=popen(command,**kwargs)
        proc.stdin.write(payload)
        proc.stdin.flush()
        return proc

    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        home=folder/"home"
        keys=deque("START\r")
        def key():
            path=home/"console.log"
            if keys and path.exists() and "START + Enter" in path.read_text("utf8"):
                return keys.popleft()
            return ""
        with (patch.object(route,"console_keys",side_effect=lambda **kw:nullcontext(key)),
              patch.object(opening,"console_keys",side_effect=lambda **kw:nullcontext(key)),
              patch.object(route,"guest_address",return_value="offline"),
              patch.object(route,"ssh_command",return_value=["fixture"]),
              patch.object(subprocess,"Popen",side_effect=only_fixture) as calls,
              link.batch_link(folder,allow_enable=enable,single_nrt=True,open_at_home=True) as wire):
            result=route.run_route(home,scope="stack",allow_enable=enable)
            if not result["stack9_authorized"]:
                raise RuntimeError("Home verification failed: "+str(result["stop_reason"]))
            opened=opening.open_after_home(folder,result,profile)
        events=list(map(json.loads,(folder/"home_open/trace.jsonl").read_text("utf8").splitlines()))
        outputs=[(r["port"],r["high"]) for r in events if r["event"]=="FIXTURE_OPEN_IO"]
        if (outputs!=[(1,1),(8,0)] or opened["acknowledged"]!=["HOME_POWER","HOME_OPEN"]
                or opened["rdk_segment"]!=2 or opened["status"]!="STOP_CONFIRMED"
                or opened["mode_switch_ms"] is not None or opened["min_stack_clearance_mm"]<=3.):
            raise RuntimeError(f"Unexpected idle opening evidence: {outputs}")
        rows=list(map(json.loads,(home/"startup_poses.jsonl").read_text("utf8").splitlines()))
        preflight,=[row for row in rows if row["event"]=="ROUTE_PREFLIGHT"]
        for field in ("tcp_m_xyzw","flange_m_xyzw"):
            ref=list(initial[field])
            ref[2]+=shift
            if math.dist(preflight[field],ref)>1.e-8:
                raise RuntimeError("Offline preflight does not match the expected starting fixture")
        if simulated_release:
            # Compare both controller readings independently of host planning.
            # The very first commanded anchor is checked against the archived
            # settled pose in the same way as the already-enabled case below.
            switch,=[row for row in rows if row["event"]=="PRE_SWITCH"]
            if (any(math.dist(switch[field],original[field])>1.e-8 for field in ("tcp_m_xyzw","flange_m_xyzw"))
                    or result["entry_checks"]["before_enable"].get("segments")
                    or not .002<math.dist(preflight["tcp_m_xyzw"][:3],start.position)<.005):
                raise RuntimeError("Expected a fresh stable post-enable pose before planning")
        if replay_switch:
            switch,=[r for r in rows if r["event"]=="PRE_SWITCH"]
            first=next(r for r in rows if r["event"]=="SWITCH_SAMPLE")
            for row,target in ((switch,initial),(first,original)):
                for field in ("tcp_m_xyzw","flange_m_xyzw","q_rad"):
                    if not math.dist(row[field],target[field])<=1.e-8:
                        raise RuntimeError("The 23:23 switch fixture differs from expected "+field)
            if first["seq"]!=switch["seq"]+1:
                raise RuntimeError("Missing first post-NRT sample")
        anchors=[r for r in rows if r["event"]=="ENTRY_ANCHOR"]
        log=(home/"console.log").read_text("utf8").splitlines()
        if split:
            chain=list(map(json.loads,(folder/"rdk-link.jsonl").read_text("utf8").splitlines()))
            if (sum("START + Enter" in line for line in log)!=1
                    or result["enable_requested"]!=enable or result["enable_confirmed"]!=enable
                    or [r["command"] for r in chain if r["event"]=="begin"]!=["station-start-open","station-open"]
                    or not chain[-1].get("bye")):
                raise RuntimeError("Incorrect measured joints, activation or split-turn handshake")
        writes=[r["io_writes"] for r in rows if r["event"]=="FIXTURE_ROUTE_IO"]
        if (calls.call_count!=1 or wire.number!=2 or writes!=[0]
                or any("io_writes=" in r and "io_writes=0 " not in r for r in log)):
            raise RuntimeError("Unexpected guest activity")
        states=list(map(json.loads,(home/"states.jsonl").read_text("utf8").splitlines()))
        legs=[r for r in states if r.get("phase")=="HOME_LEG"]
        if split:
            arm=_verify_arm_receipt(result,rows,legs,original)
        evidence=_verify_preflight_replay(result,rows,legs,original,enable) if replay_preflight else {}
        if replay_drift:
            evidence=_verify_drift_replay(result,rows,states,legs,enable)
        if recording==_LIFT_STOP:
            samples=[r for r in rows if r["event"]=="SWITCH_SAMPLE"]
            if len(samples)!=20 or any(math.dist(a[k],b[k])>1.e-8 for a,b in zip(samples,reads)
                                      for k in ("tcp_m_xyzw","flange_m_xyzw","q_rad")):
                raise RuntimeError("13:59 NRT reads do not match the recording")
            evidence=dict(measured_switch_samples=len(samples),simulation_only=True,
                          archived_feedback_separate=_lift_feedback(),
                          simulated_motion_from_lock=True,
                          lift_twin=result["entry_checks"]["locked"]["segments"][0]["lift_twin"])
        switches=sum(r.startswith("PK SWITCH ") for r in log)
        if (not result["complete"] or not result["stack9_authorized"] or result["status"]!="STOP_CONFIRMED"
                or keys or len(anchors)!=len(kinds)-1 or [l["kind"] for l in legs]!=kinds or switches!=1
                or any(math.dist(a["command_tcp_m_xyzw"],pt.position+pt.rotation)>1.e-8
                       for a,(_,pt) in zip(anchors,plan))):
            raise RuntimeError(f"Home replay failed for {recording}: {result.get('stop_reason')} {log[-8:]}")
        checks=result["entry_checks"]
        after_up=checks["after_up"]["min_stack_clearance_mm"]
        if recording==S4_RESTART and not (
                all(checks[k]["inspected_layers"]==2 for k in ("preview","before_smooth","locked"))
                and checks["locked"]["min_table_clearance_mm"]>3. and any("closed OK" in line for line in log)):
            raise RuntimeError("S4 inspected vertical recovery was not verified")
        if (any(not checks[stage]["open_at_home"] or not checks[stage]["vertical_exit"]
                for stage in ("preview","before_smooth","locked"))
                or not math.isfinite(after_up) or after_up<=3.):
            raise RuntimeError(f"Unexpected vertical exit or inadequate clearance in {recording}")
        return dict(archive=recording,simulated_raise_mm=shift*1000,status=result["status"],
                    **evidence,
                    **(dict(turn_deg=turns,enable=enable,recorded_joints_match=not replay_switch,
                            arm_review=arm,start_prompts=1) if split else {}),
                    **(dict(measured_switch_tcp_flange_match=True,post_switch_joints_synthetic=True,
                            synthetic_joint_offset_deg={"J5":.251},recorded_post_switch_q_available=False,
                            simulation_only=True) if replay_switch else {}),
                    **(dict(synthetic_disabled_pose=True,
                            release_shift_mm=1000*math.dist(preflight["tcp_m_xyzw"][:3],start.position),
                            release_shift_deg=route.angle(RigidTransform(initial["tcp_m_xyzw"][:3],
                                                                         initial["tcp_m_xyzw"][3:]),start))
                       if simulated_release else {}),
                    start_distance_mm=1000*math.dist(start.position,profile.home.position),steps=kinds,
                    distance_mm=[d*1000 for d in distances],anchors=len(anchors),
                    mode_switches=switches,io_writes_during_return=writes[0],idle_output_sequence=outputs,
                    idle_open_clearance_mm=opened["min_stack_clearance_mm"],
                    vertical_exit=checks["locked"]["vertical_exit"],after_up_clearance_mm=after_up,
                    inspected_layers=checks["locked"].get("inspected_layers"),
                    min_table_clearance_mm=checks["locked"]["min_table_clearance_mm"],
                    min_stack_clearance_mm=checks["locked"]["min_stack_clearance_mm"],
                    stop_reason=result.get("stop_reason"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timing",action="store_true",help="Run recorded S1 timing through the offline fixture")
    mode.add_argument("--s2-timing",action="store_true",help="Offline S2 path with concurrent recorded track replay")
    mode.add_argument("--persistent",action="store_true",help="Temporary offline S2 multi-segment fixture with idle review")
    mode.add_argument("--persistent-via-work",action="store_true",
                      help="Use the S2 return stop at 21:43:34 for initial Home in the offline multi-segment test")
    mode.add_argument("--station-task",action="store_true",
                      help="One NRT cycle from Home through the archived S2 task and back, offline fixture only")
    mode.add_argument("--station-from-park",action="store_true",
                      help="Offline entry from the original parking pose and Dec 17 S1 task with aligned Home")
    mode.add_argument("--station-direct-s4",action="store_true",help="Offline direct task for Dec 17 S4 green")
    mode.add_argument("--station-s3-return",action="store_true",
                      help="Replay the Dec 17 S3 green split return from its recorded LOCKED orientation")
    mode.add_argument("--station-tool-startup","--station-tool-recheck",dest="station_tool_recheck",
                      action="store_true",help="16:30 S4 archived path with repeated tool mismatches on return")
    mode.add_argument("--station-mode-s1",action="store_true",
                      help="Replay 18:35 S1 placement with an UNKNOWN getter in the archived descent window")
    mode.add_argument("--station-home-segments",action="store_true",
                      help="Verify four archived low S1 starts and one simulated raised control, no robot")
    mode.add_argument("--station-home-222945",action="store_true",
                      help="Replay Dec 24 measured joints, upright escape, split Home turn and opening with and without drive release")
    mode.add_argument("--station-home-230151",action="store_true",
                      help="Replay the settled 23:01 start, already enabled and after a synthetic bounded brake shift")
    mode.add_argument("--station-home-232321",action="store_true",
                      help="Replay measured 23:23 TCP/flange switch with synthetic J5 shift, then verify Home and IO")
    mode.add_argument("--station-home-132118",action="store_true",
                      help="Replay Dec 27 preflight with measured joints, TCP and flange, with and without simulated enable")
    mode.add_argument("--station-home-134300",action="store_true",
                      help="Replay 19 recorded NRT reads then a synthetic hold after J1/J3 drift at pair 10")
    mode.add_argument("--station-home-135935",action="store_true",
                      help="13:59 measured switch, then simulated motion and idle opening from the locked pose")
    mode.add_argument("--station-s4-release",action="store_true",
                      help="Offline Dec 18 S4 red task with readiness drop after OPEN")
    mode.add_argument("--station-s4-restart",action="store_true",
                      help="Offline Dec 18 low S4 restart with archived TCP and flange feedback")
    args = parser.parse_args()
    if args.station_direct_s4 or args.station_tool_recheck or args.station_mode_s1:
        args.station_from_park=True
    sources = _snapshot(SOURCE)
    if args.station_home_135935:
        sources["fixture.hpp"]=_lift_header(sources["fixture.hpp"])
    if args.station_s3_return:
        # Recreate the measured offset from nominal Home in an isolated
        # fixture. Do not mutate the stored incident or the installed source.
        sys.path.insert(0,str(SOURCE.parents[1]))
        recorded = b".1423717588186264"
        if sources["fixture.hpp"].count(recorded)!=1:
            raise RuntimeError("Unexpected S3 lock fixture")
        adjusted = repr(_shift_s3_lock(float(recorded))).encode("ascii")
        sources["fixture.hpp"] = sources["fixture.hpp"].replace(recorded, adjusted)
    if args.station_home_segments or args.station_s4_restart:
        sources["fixture.hpp"]=_home_segment_fixture(sources["fixture.hpp"],s4_restart=args.station_s4_restart)
    if args.station_mode_s1:
        # The original S1 diagnostic targets the descent after the third
        # task output. This replay includes two additional idle writes before
        # the task. Keep its spatial window and fault/mode assertions intact.
        marker=b'scenario=="enable-route-park-mode-s1" && mode!=flexiv::IDLE && ioWrites==3'
        if sources["fixture.hpp"].count(marker)!=1:
            raise RuntimeError("Unexpected offline S1 descent trigger")
        sources["fixture.hpp"]=sources["fixture.hpp"].replace(marker,marker[:-1]+b'5')
    payload = json.dumps({k:base64.b64encode(sources[k]).decode("ascii")
                          for k in ("session.cpp","fixture.hpp","test_guest.py","test_local_cadence.py")}).encode()
    digest = hashlib.sha256(payload).hexdigest()
    print("Fixture source SHA256",digest,flush=True)
    if (args.station_home_segments or args.station_s4_restart or args.station_home_222945
            or args.station_home_230151 or args.station_home_232321 or args.station_home_132118
            or args.station_home_134300 or args.station_home_135935):
        transport=ssh_command(guest_address())
        results=[]
        starts=(("190242","768446"),("190300","889384"),*_EXTRA_S1)
        cases=[(stamp,f"pick_20261217_{stamp}_{suffix}",False,False) for stamp,suffix in starts]
        cases.append(("190300","pick_20261217_190300_889384",True,False))
        if args.station_s4_restart:
            cases=[("165436",S4_RESTART,False,False)]
        if args.station_home_222945:
            cases=[("222945",_JOINT_START,False,enable) for enable in (False,True)]
        if args.station_home_230151:
            cases=[("230151",_SETTLED_START,False,enable) for enable in (False,True)]
        if args.station_home_232321:
            cases=[("232321",_SWITCH_STOP,False,False)]
            print("23:23 replay | Measured switch TCP and flange. No archived post-switch q. "
                  "J5 +0.251 deg is synthetic. No physical motion.",flush=True)
        if args.station_home_132118:
            cases=[("132118",_PREFLIGHT_STOP,False,enable) for enable in (False,True)]
            print("13:21 replay | Measured preflight joints, TCP and flange only. "
                  "All later feedback is simulated with zero release and switch drift.",flush=True)
        if args.station_home_134300:
            cases=[("134300",_DRIFT_STOP,False,enable) for enable in (True,False)]
            print("13:43 replay | Measured 19 switch reads through J1/J3 drift. "
                  "Hold last reading for synthetic recovery. No physical motion.",flush=True)
        if args.station_home_135935:
            cases=[("135935",_LIFT_STOP,False,False)]
            print("13:59 | Archived switch. Motion and IO after lock are simulated.",flush=True)
        for stamp,recording,raised,enable in cases:
            scene=("enable-" if enable else "")+"route-measured-"+stamp+("-raised" if raised else "")
            if recording==_SETTLED_START and enable:
                scene+="-shift"
            argv=["./pick_fixture",scene,"--stack9-persistent"]+(["--enable"] if enable else [])
            task=f"    rc=subprocess.run({argv!r},cwd=tmp).returncode\n    sys.exit(rc)"
            cmd="python3 -I -c "+shlex.quote("import sys\n"+CHECK+task)+f" {digest} {len(payload)}"
            results.append(verify_measured_home([*transport,cmd],payload,recording,raised=raised,enable=enable))
        print(json.dumps(dict(offline_fixture=True,robot_connected=False,results=results)),flush=True)
        return 0
    task = ("    subprocess.run(['./pick_fixture','park','--camera-stack-batch'],cwd=tmp,check=True)"
            if args.timing or args.s2_timing else "    run(['/usr/bin/python3','-B','-c'," + repr(SUITE) + "])")
    via_work=args.persistent_via_work or args.station_task
    persistent=args.persistent or via_work or args.station_from_park or args.station_s3_return or args.station_s4_release
    if persistent:
        scene=("route-task-recheck-release" if args.station_s4_release else
               "route-task-green-return" if args.station_s3_return else
               "enable-route-park-mode-s1" if args.station_mode_s1 else
               "enable-route-park-tool-return" if args.station_tool_recheck else
               "enable-route-park" if args.station_from_park else
               "enable-route-measured-214334" if via_work else "enable-route-measured-tool-transient")
        task=f"    subprocess.run(['./pick_fixture',{scene!r},'--stack9-persistent','--enable'],cwd=tmp,check=True)"
    command = "python3 -I -c " + shlex.quote(CHECK + task) + f" {digest} {len(payload)}"
    argv = [*ssh_command(guest_address()),command]
    if persistent:
        return verify_persistent(argv,payload,via_work=via_work,
                                 station_task=args.station_task or args.station_from_park or args.station_s3_return or args.station_s4_release,
                                 from_park=args.station_from_park,direct_s4=args.station_direct_s4,
                                 tool_recheck=args.station_tool_recheck,mode_s1=args.station_mode_s1,
                                 s3_return=args.station_s3_return,s4_release=args.station_s4_release)
    if args.timing or args.s2_timing:
        return timing(argv,payload,s2=args.s2_timing)
    return subprocess.run(argv,input=payload).returncode


if __name__=="__main__":
    raise SystemExit(main())
