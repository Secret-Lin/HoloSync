"""One pinned SSH/RDK process for a supervised Stack9 run.

One station-task owns entry, one transfer and return, with a single stop.
BEGIN selects a restricted guest state machine. It never sends START or an IO.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from holosync.stack9_state_log import current_audit
import json
from pathlib import Path
import subprocess
import time


LAUNCH = "bash /home/operator/holosync_ws/three_pick/launch.sh "
VERSION = "STACK9_V18"
OPEN_FEATURE = "STATION_OPEN_V1"
HELLO = f"PK PERSISTENT {VERSION}"
TASK_FEATURES = {"station-task":"STATION_TASK_V2", "station-resume":"STATION_RESUME_V2"}
FEATURES = {"station-start":"STATION_START_V2", "station-open":OPEN_FEATURE,
            "station-home": "STATION_HOME_V2", "work-entry": "WORK_ENTRY_V2",
            "camera-stack-batch": "CAMERA_STACK_BATCH_V9", **TASK_FEATURES}
_active = ContextVar("stack9_persistent_link", default=None)


def current():
    return _active.get()


def require_stopped():
    link = current()
    if link is None:
        return
    if (not link.finished or link.exit_code != 0 or link.closed
            or link.proc is None or link.proc.poll() is not None):
        raise RuntimeError("No verified stopped Stack9 connection. Check controller locally.")


def session_command(command, guest_address, ssh_command):
    link = current()
    if link is None:
        return [*ssh_command(guest_address()), command]
    if link.transport is None:
        link.transport = tuple(ssh_command(guest_address()))
    return [*link.transport, command]


class StackLink:
    def __init__(self, folder, allow_enable, *, single_nrt=False, open_at_home=False, home_only=False):
        if home_only and not open_at_home:
            raise ValueError("Observation Home requires the surveyed entry with whole-arm review")
        if open_at_home and not single_nrt:
            raise ValueError("Home opening requires the full Stack9 session")
        self.folder = Path(folder)
        self.single_nrt = single_nrt
        self.open_at_home = open_at_home
        self.home_only = home_only
        self.allow_enable = allow_enable
        self.transport = self.proc = self.part = self.on_sample = None
        self.number = 0
        self.finished = self.negotiated = self.closed = False
        self.exit_code = None
        self.expected = {"station-start"} if open_at_home else {"station-start", "station-home"}
        self.last_joint_ns = 0
        self.tool_verified_at_start = False

    def log(self, event, **fields):
        path = self.folder/"rdk-link.jsonl"
        # Timestamp at submission, in both motion and operator clock domains.
        row = dict(event=event, monotonic_s=time.perf_counter(), takeover_clock_s=time.monotonic(),
                   segment=self.number, kind=self.part, local_pid=getattr(self.proc,"pid",None), **fields)
        audit = current_audit()
        if audit is not None:
            audit.jsonl(path, row, append=True)
        else:
            # Stopped receipts are committed only after the segment journal drains.
            with path.open("a", encoding="utf8") as f:
                print(json.dumps(row), file=f)

    def bind_camera(self, feed, base):
        if feed is not None and hasattr(feed,"set_arm_reference"):
            feed.set_arm_reference(base)
            self.on_sample = feed.observe_arm_sample

    def open(self, argv, feature, kwargs):
        if self.home_only and self.number:
            raise ValueError("Home-only session cannot start a second segment")
        if self.closed or self.transport is None or tuple(argv[:-1]) != self.transport:
            raise RuntimeError("Stack9 link unavailable or SSH route changed. No reconnect.")
        if self.number and (not self.finished or self.proc.poll() is not None):
            raise RuntimeError("Stack9 link lost or previous segment not verified. No reconnect.")
        suffix = " --enable" if not self.number and self.allow_enable else ""
        kind = next((k for k in self.expected if argv[-1] == LAUNCH+k+suffix), None)
        if kind is None or FEATURES[kind] != feature:
            raise ValueError("Unexpected Stack9 segment, feature or drive authorization")
        if not self.number:
            self.proc = subprocess.Popen([*self.transport,LAUNCH+"stack9-persistent"+suffix], **kwargs)
        self.number += 1
        self.part, self.finished, self.exit_code = kind, False, None
        self.log("opening")
        return self.proc

    def begin(self, send):
        if not self.negotiated or self.finished:
            raise RuntimeError("No persistent guest handshake")
        command = "station-start-open" if self.open_at_home and self.number==1 else self.part
        send(f"BEGIN {self.number} {command}")
        self.log("begin",command=command)

    def end(self, line, status):
        fields = line.split()
        if (len(fields)!=4 or fields[:3]!=["PK","END",str(self.number)]
                or not fields[3].isascii() or not fields[3].isdecimal()
                or len(fields[3])>3 or status=="unconfirmed" or self.exit_code is not None):
            raise ValueError("Missing stop evidence or invalid Stack9 END")
        self.exit_code = int(fields[3])
        self.log("end", status=status, exit_code=self.exit_code)

    def receipt(self, result):
        result.update(rdk_link=VERSION, rdk_segment=self.number, rdk_segment_kind=self.part)
        approved = bool(self.negotiated and self.exit_code == 0 and result["status"]=="STOP_CONFIRMED"
                        and (result["complete"] or result.get("clean_handoff_stop")))
        if approved and self.open_at_home and self.number==1:
            self.finished = True
            self.expected = set() if self.home_only else {"station-open"}
        elif approved and self.single_nrt:
            self.finished = True
            # A visual hold ends the active interval. The only permitted
            # successor starts at observation Home after explicit RESUME.
            self.expected = {"station-resume" if result.get("clean_handoff_stop") else "station-task"}
        elif approved:
            self.finished = True
            self.expected = {"station-start":{"work-entry"}, "station-home":{"work-entry"}, "work-entry":{"camera-stack-batch"},
                             "camera-stack-batch":{"camera-stack-batch"} if result.get("clean_handoff_stop")
                             else {"station-home"}}[self.part]
        else:
            self.expected = set()
        self.log("receipt", verified=approved)

    def close(self):
        if self.closed or self.proc is None:
            return
        self.closed = True
        proc = self.proc
        normal = self.finished and self.exit_code==0
        clean = False
        try:
            try:
                if proc.poll() is None:
                    proc.stdin.write(b"QUIT\n" if self.exit_code is not None else b"STOP\n")
                    proc.stdin.flush()
                if self.exit_code is None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=9)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
            if normal and proc.returncode==0:
                clean = b"PK BYE" in (line.strip() for line in proc.stdout)
        finally:
            if not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            proc.stdout.close()
            self.log("closed", process_exit_code=proc.returncode, bye=clean)
        if normal and not clean:
            raise RuntimeError("Stack9 RDK shutdown not acknowledged. Check controller locally.")


@contextmanager
def batch_link(folder, *, allow_enable, single_nrt=False, open_at_home=False, home_only=False):
    if current() is not None:
        raise RuntimeError("Nested Stack9 link refused")
    link = StackLink(folder, allow_enable, single_nrt=single_nrt,open_at_home=open_at_home,
                     home_only=home_only)
    token = _active.set(link)
    try:
        yield link
    finally:
        try:
            link.close()
        finally:
            _active.reset(token)
