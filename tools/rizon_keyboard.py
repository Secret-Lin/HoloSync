"""Supervised single-key Rizon 4 TCP jogs in robot base coordinates."""
import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rizon_home import PICK_BASE_RADIUS_MM
from holosync.spatial import RigidTransform
from holosync.station_init import DEFAULT_STATION, read_json, station_edit
from tools.rizon_inward import check_pose, xyz
from tools.rizon_session import console_keys
from tools.rizon_three_pick import LAUNCH, Operator, run_session
from tools.rizon_vm import guest_address, ssh_command

DIRECTIONS = dict(w="X+", s="X-", a="Y+", d="Y-", f="Z+", v="Z-")
STEPS = {"1": 1, "2": 5, "3": 10}
OUTPUTS = dict(p="POWER", c="CLOSE", o="OPEN")
HELP = ("W/S +X/-X | A/D +Y/-Y | F/V +Z/-Z | 1/2/3 = 1/5/10 mm | R measured TCP\n"
        "P power DO1 HIGH (may actuate jaws) | C close DO8 HIGH | O open DO8 LOW | G disabled\n"
        "Tap once, wait for READY. Space / Esc / Ctrl+C / Enter outside confirmation stops and exits.")


class KeyboardTrial:
    phase = "START"
    cycle = lift_verified = lift_confirmed = return_verified = placed = False
    turn = home = grasp_height = control_anchor = None

    def __init__(self, cfg):
        if (cfg["robot_serial"] != "Rizon 4-EXAMPLE" or cfg["position_mm"] != [0, 0, 200]
                or cfg["rotation_xyzw"] != [0, 0, 0, 1]):
            raise ValueError("Keyboard requires station01 Rizon 4 with configured +200 mm aligned TCP")
        self.ref = dict(kind="configured_tcp", position_in_flange=[0, 0, .2],
                        rotation_in_flange=cfg["rotation_xyzw"])
        self.tool = RigidTransform([0, 0, .2])


class KeyboardOperator(Operator):
    guest_feature = "KEYBOARD_V1"
    start_prompt = "Check tool, clearance, isolated workcell and stop access. START + Enter enters jog mode."

    def __init__(self, trial, emit, record, *, allow_enable=False):
        super().__init__(trial, emit, record, allow_enable=allow_enable)
        self.smooth = True
        self.step = 1
        self.preview = self.origin = self.target = self.actual = None
        self.powered = False
        self.jaw_command = None
        self.completed = []

    def request(self, op, args=""):
        self.expected, self.pending = op, self.seq
        self.prompt, self.typed = False, ""
        command = f"{op} {self.seq}{args}"
        self.emit("REQUEST " + command)
        return command

    def done(self, line, now):
        op = self.expected
        if not self.pending or line != f"PK DONE {self.pending} {op}":
            raise ValueError("Mismatched keyboard acknowledgment")
        if op == "ENABLE":
            self.enable_confirmed = True
            self.confirmation = "START"
            self.preview = None
            self.history.clear()
        elif op == "START":
            if (not self.reference or self.start_checks != 3 or
                    self.reference["sample_seq"] != self.seq or self.start_confirmed):
                raise ValueError("Missing keyboard start reference")
            p = self.reference["tcp_m_xyzw"]
            self.origin = self.target = RigidTransform(p[:3], p[3:])
            self.start_confirmed = True
            self.trial.phase = "KEYS"
            self.emit(HELP)
        elif op in ("POWER", "OPEN", "CLOSE"):
            if op == "POWER":
                self.powered = True
            else:
                self.jaw_command = op
            self.blocked_until = now + .5
            self.emit("DO write acknowledged. Physical jaw position unknown.")
        elif op != "JOG":
            raise ValueError("Unknown keyboard action")
        self.completed.append(op)
        self.pending = self.expected = None
        self.emit(line)

    def startup(self, mode, pose, now, char, pong):
        radius_mm = 1000. * math.hypot(*self.actual.position)
        if radius_mm > PICK_BASE_RADIUS_MM:
            raise ValueError(f"Keyboard start TCP base radius {radius_mm:.2f} mm > {PICK_BASE_RADIUS_MM:g} mm")
        if self.seq == 1 and mode == "DISABLED" and self.allow_enable:
            self.confirmation = "ENABLE"
        enabling = self.confirmation == "ENABLE"
        expected = (("ENABLING" if self.pending else "DISABLED") if enabling else
                    ("STARTING" if self.pending else "IDLE"))
        if mode != expected:
            raise ValueError(f"Expected {expected}, got {mode}")
        if mode == "STARTING":
            if self.switch_at is None or self.mode_switch_ms is None or self.start_checks >= 3:
                raise ValueError("Invalid keyboard mode transition")
            if not self.start_checks:
                self.first_starting = pose
            self.start_checks += 1
        if self.pending:
            return pong
        if self.preview:
            check_pose(self.actual, self.preview, .65, .25, "TCP drifted before confirmation")
        self.history.append((now, self.actual))
        if len(self.history) < 7 or now - self.history[0][0] < .15:
            return pong
        for _, prior in self.history:
            check_pose(self.actual, prior, .65, .25, "Unstable TCP")
        reply = self.confirm_startup(enabling, now, char, pong)
        if reply is not None:
            return reply
        if enabling:
            if self.enable_requested or not self.allow_enable:
                raise ValueError("Unexpected enable")
            self.enable_requested = True
        else:
            self.pre_start = pose
        return self.request(self.confirmation)

    def confirm_startup(self, enabling, now, char, pong):
        """Return None when authorized, otherwise the heartbeat or stop reply."""
        if not self.prompt:
            self.preview = self.actual
            self.emit("CURRENT TCP BASE mm " + xyz(self.actual))
            self.emit("Type ENABLE + Enter to enable drives (brakes may release)." if enabling else
                      self.start_prompt)
            self.prompt = True
            return pong
        if char not in ("\r", "\n"):
            return pong
        if self.typed != self.confirmation:
            return "STOP"
        return None

    def state(self, line, row, now, char=""):
        fields = line.split()
        if len(fields) != 11 or fields[:3] != ["PK", "STATE", str(self.seq+1)]:
            raise ValueError("Unexpected keyboard state sequence")
        self.seq += 1
        mode = fields[3]
        pose = list(map(float, fields[4:]))
        if not all(map(math.isfinite, pose)) or abs(math.hypot(*pose[3:])-1) > .001:
            raise ValueError("Invalid flange feedback")
        self.actual = RigidTransform(pose[:3], pose[3:]).compose(self.trial.tool)
        self.record(dict(seq=self.seq, time=now, mode=mode, pending=self.expected,
                         tcp_base_m=vars(self.actual), demand=vars(self.target) if self.target else None))
        pong = f"PONG {self.seq}"
        if self.trial.phase == "START":
            return self.startup(mode, pose, now, char, pong)
        if (not self.start_confirmed or self.trial.phase != "KEYS" or
                mode != ("MOVING" if self.expected == "JOG" else "ACTIVE")):
            raise ValueError("Unexpected keyboard control state")
        if self.pending or now < self.blocked_until:
            return pong
        check_pose(self.actual, self.target, 2., .25, "Keyboard TCP not at target")
        if not self.prompt:
            self.prompt = True
            self.emit(f"READY | TCP BASE mm {xyz(self.actual)} | step {self.step} mm")
            return pong
        key = char.lower()
        if key in DIRECTIONS:
            axis = DIRECTIONS[key]
            pos = list(self.target.position)
            pos["XYZ".index(axis[0])] += (.001 if axis[1] == "+" else -.001)*self.step
            radius_mm = 1000. * math.hypot(*pos)
            if radius_mm > PICK_BASE_RADIUS_MM:
                self.emit(f"Rejected: target base radius {radius_mm:.2f} mm > {PICK_BASE_RADIUS_MM:g} mm.")
                return pong
            if math.dist(self.origin.position, pos) > .595:
                self.emit("Rejected: near session displacement limit.")
                return pong
            self.target = RigidTransform(pos, self.origin.rotation)
            self.emit("TARGET TCP BASE mm " + xyz(self.target))
            return self.request("JOG", f" {axis} {self.step}")
        if key in OUTPUTS:
            op = OUTPUTS[key]
            if not self.powered and op != "POWER":
                self.emit("Ignored. Verify jaw clearance, then P for DO1 power first.")
            elif (self.powered and op == "POWER") or op == self.jaw_command:
                self.emit("Already requested. No new IO write.")
            else:
                return self.request(op)
        elif key in STEPS:
            self.step = STEPS[key]
            self.emit(f"Step {self.step} mm")
        elif key == "r":
            self.emit(f"TCP BASE mm {xyz(self.actual)} | xyzw {self.actual.rotation}")
        elif key:
            self.emit("Ignored. " + HELP)
        return pong


def simulated_keys(op):
    confirmations = deque()
    sent = set()
    actions = deque("wasdfvpcor ")
    def read():
        if not op.prompt:
            return ""
        if op.trial.phase == "START":
            if op.confirmation not in sent:
                sent.add(op.confirmation)
                confirmations.extend(op.confirmation + "\r")
            return confirmations.popleft() if confirmations else ""
        if not actions or getattr(read, "last", None) == op.seq:
            return ""
        read.last = op.seq
        return actions.popleft()
    return read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=HELP, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", action="store_true", help="Interactive real robot, local supervision required")
    group.add_argument("--practice", action="store_true", help="Interactive keys with a simulated robot and IO")
    group.add_argument("--fixture", action="store_true", help="Automated offline guest simulation only")
    parser.add_argument("--enable", action="store_true", help="Allow separate typed ENABLE if needed")
    args = parser.parse_args(argv)
    cfg = read_json(DEFAULT_STATION)["robot"]["configured_tcp"]
    trial = KeyboardTrial(cfg)
    kind = "live" if args.live else "practice" if args.practice else "fixture"
    folder = ROOT/"artifacts/rizon_sessions"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_keyboard_" + kind)
    folder.mkdir(parents=True)
    print("Folder:", folder, flush=True)
    guard = station_edit(folder.parent/"rizon_control_or_probe") if args.live else nullcontext()
    with guard, (folder/"console.log").open("x", encoding="utf8") as log, \
            (folder/"states.jsonl").open("x", encoding="utf8") as states:
        def emit(message):
            print(message, flush=True)
            print(message, file=log, flush=True)
        op = KeyboardOperator(trial, emit, lambda item: states.write(json.dumps(item, allow_nan=False)+"\n"),
                              allow_enable=args.enable)
        if args.live:
            emit("LIVE | NO collision/table sensing. Supervise each step. No auto Home, IO reset or disable.")
            mode, keys = "keyboard", console_keys(single_press=True)
        elif args.practice:
            emit("OFFLINE PRACTICE | interactive keys, simulated robot and IO only")
            mode, keys = "keyboard-fixture", console_keys(single_press=True)
        else:
            emit("OFFLINE FIXTURE | scripted input, simulated robot and IO only")
            mode, keys = "keyboard-fixture", nullcontext(simulated_keys(op))
        with keys as key:
            command = LAUNCH + mode + (" --enable" if args.enable else "")
            result = run_session([*ssh_command(guest_address()), command], op, lambda _: None, key, emit)
        if args.fixture and op.completed != (["ENABLE"] if args.enable else []) + ["START"] + ["JOG"]*6 + ["POWER","CLOSE","OPEN"]:
            result["complete"] = False
        result.update(fixture=not args.live, session_kind=kind, acknowledged=op.completed,
                      last_tcp_base_m=vars(op.actual) if op.actual else None)
        (folder/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        return 0 if result["complete"] else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        sys.exit(f"Keyboard: {exc}")
