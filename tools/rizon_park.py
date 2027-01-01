"""Return to the camera-clear station Home. Legacy park fixtures remain replayable."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rizon_home_config import DEFAULT_HOME
from holosync.rizon_tcp import verify_tcp
from holosync.spatial import RigidTransform
from holosync.station_init import read_json, station_edit
from holosync.workcell_registration import measurement_digest
from tools.rizon_home_first import angle, check_home_approach
from tools.rizon_inward import InwardTrial, check_pose, fixture_keys, station as home_station, xyz
from tools.rizon_session import console_keys
from tools.rizon_three_pick import LAUNCH, Operator, run_session
from tools.rizon_vm import guest_address, ssh_command


def checked_pose(values):
    if (len(values) != 7 or not all(math.isfinite(v) for v in values)
            or abs(math.hypot(*values[3:]) - 1) > 1e-6):
        raise ValueError("Expected finite xyz metres and a unit xyzw quaternion")
    return RigidTransform(values[:3], values[3:])


class ParkTrial(InwardTrial):
    def __init__(self, ref, home, record):
        super().__init__(ref, home)
        if (record["kind"] != "operator_designated_park" or record["schema_version"] != 1
                or record["frame"] != "rizon_base" or record["units"] != "m"
                or record["quaternion_order"] != "xyzw"
                or any(record[k] != ref[k] for k in ("robot_serial", "tool_id"))):
            raise ValueError("Unexpected station, tool or park coordinate frame")
        def pose(field):
            p = record[field]
            return checked_pose([*p["position"], *p["rotation"]])
        self.park = pose("tcp")
        verify_tcp(ref, pose("configured_flange_tcp"))
        verify_tcp(ref, pose("flange").inverse().compose(self.park))
        self.park_q = tuple(record["q_rad"])
        if len(self.park_q) != 7 or not all(map(math.isfinite, self.park_q)):
            raise ValueError("Invalid recorded parking joints")


def station():
    ref, home = home_station()
    park = read_json(DEFAULT_HOME.with_name("rizon-park.json"))
    if (park.pop("sha256") != measurement_digest(park)
            or park["home_sha256"] != read_json(DEFAULT_HOME)["sha256"]):
        raise ValueError("Park record or its reference Home changed")
    return ParkTrial(ref, home, park)


class ParkOperator(Operator):
    guest_feature = "PARK_ONLY_V1"

    def __init__(self, trial, emit, record, *, allow_enable=False, via_home=False):
        super().__init__(trial, emit, record, allow_enable=allow_enable)
        self.via_home = via_home
        if via_home:
            self.guest_feature = "PARK_VIA_HOME_V1"
        self.entry_turns = 0
        self.entry_turns_needed = 0
        self.pivot = self.home_observation = None
        self.smooth = True
        self.home_verified = self.park_verified = self.authorized = False
        self.preview = self.final = self.joint_delta_deg = None
        self.turns_left = None

    def home_goal(self, line):
        if self.seq or self.home_verified:
            raise ValueError("Late or repeated guest Home")
        pose = checked_pose(list(map(float, line.split()[2].split(","))))
        check_pose(pose, self.trial.home, 1e-5, 1e-5, "Guest Home differs from saved Home")
        self.home_verified = True

    def park_goal(self, line):
        if self.seq or not self.home_verified or self.park_verified:
            raise ValueError("Unexpected guest Park")
        pose = checked_pose(list(map(float, line.split()[2].split(","))))
        check_pose(pose, self.trial.park, 1e-5, 1e-5, "Guest Park differs from saved Park")
        self.park_verified = True

    def park_joints(self, line):
        if self.expected != "PARK_LOCK" or self.joint_delta_deg is not None:
            raise ValueError("Unexpected parking joints")
        q = list(map(float, line.split()[2].split(",")))
        if len(q) != 7 or not all(map(math.isfinite, q)):
            raise ValueError("Invalid measured parking joints")
        self.joint_delta_deg = [math.degrees(a-b) for a, b in zip(q, self.trial.park_q)]
        self.record(dict(joints_rad=q, delta_from_recorded_deg=self.joint_delta_deg))
        self.emit(f"Measured joints vs saved park: max difference {max(map(abs, self.joint_delta_deg)):.2f} deg")

    def lock_reference(self, line):
        super().lock_reference(line)
        locked = checked_pose(self.reference["tcp_m_xyzw"])
        check_pose(locked, self.preview, 2., 1., "TCP changed since authorization")
        if self.via_home:
            _, entry_angle = check_home_approach(locked, self.trial.home, "LOCKED")
            if entry_angle > .25:
                self.entry_turns_needed = math.ceil(entry_angle / 2.95)
        else:
            self.set_turn_reference(locked)

    def set_turn_reference(self, pose):
        check_pose(pose, self.trial.home, 2., .35, "Parking turn reference outside Home")
        self.turns_left = max(1, math.ceil(angle(pose, self.trial.park) / 2.95))

    def park_pivot(self, line):
        if not self.via_home or self.expected != "ENTRY_LOCK" or self.pivot is not None:
            raise ValueError("Unexpected Home handoff")
        pose = checked_pose(list(map(float, line.split()[2].split(","))))
        self.set_turn_reference(pose)
        self.pivot = pose
        self.record(dict(home_turn_reference_tcp_base=vars(pose)))

    def request(self, op):
        self.expected, self.pending = op, self.seq
        self.prompt, self.typed = False, ""
        return f"{op} {self.seq}"

    def done(self, line, now):
        action = self.expected
        ack = "START" if action == "SMOOTH" else action
        if self.pending is None or line != f"PK DONE {self.pending} {ack}":
            raise ValueError("Unexpected parking acknowledgement")
        if action == "ENABLE":
            self.enable_confirmed = True
            self.history.clear()
        elif action == "SMOOTH":
            if not self.reference or self.reference["sample_seq"] != self.seq or self.start_checks != 3:
                raise ValueError("Missing verified start reference")
            self.start_confirmed = True
            self.trial.phase = "HOME_LINE" if self.via_home else "TURN"
        elif action in ("ENTRY_LINE", "ENTRY_TURN"):
            self.trial.phase = "HOME_TURN"
        elif action == "ENTRY_LOCK":
            if self.pivot is None:
                raise ValueError("Missing Home turn reference")
            self.trial.phase = "TURN"
            self.emit("HOME VERIFIED | Continuing to Park in the same control session")
        elif action == "PARK_TURN":
            self.turns_left -= 1
        elif action == "PARK_LINE":
            self.trial.phase = "LOCK"
        elif action == "PARK_LOCK":
            if self.joint_delta_deg is None:
                raise ValueError("Missing measured arrival joints")
            self.trial.phase = "VERIFY"
        else:
            raise ValueError("Unknown parking acknowledgement")
        self.pending = self.expected = None
        self.emit(line)

    def startup(self, tcp, flange, mode, now, char, pong):
        expected_mode = {"ENABLE": "ENABLING", "SMOOTH": "STARTING"}.get(self.expected, "IDLE")
        if mode == "DISABLED" and self.pending is None and self.allow_enable and not self.enable_requested:
            expected_mode = "DISABLED"
        if mode != expected_mode:
            raise ValueError(f"Expected {expected_mode}, got {mode}")
        if self.via_home:
            check_home_approach(tcp, self.trial.home, mode)
        else:
            check_pose(tcp, self.trial.home, 2., .35, "Start outside saved Home")
        if self.preview is not None:
            check_pose(tcp, self.preview, 2. if mode == "STARTING" else .65,
                       1. if mode == "STARTING" else .25, "Start changed since preview")
        if mode == "STARTING":
            if self.switch_at is None or self.mode_switch_ms is None or self.start_checks >= 3:
                raise ValueError("Invalid mode switch")
            if not self.start_checks:
                self.first_starting = flange
            self.start_checks += 1
        if self.pending is not None:
            return pong
        self.history.append((now, tcp))
        if len(self.history) < 7 or now-self.history[0][0] < .15:
            return pong
        for _, prior in self.history:
            check_pose(tcp, prior, .65, .25, "Unstable start")
        if not self.authorized:
            if not self.prompt:
                self.preview = tcp
                if self.via_home:
                    travel, turn = check_home_approach(tcp, self.trial.home, mode)
                    self.emit(f"CURRENT {xyz(tcp)} -> HOME {xyz(self.trial.home)} mm in robot base. "
                              f"Translate {travel:.1f} mm at fixed orientation, then turn {turn:.2f} deg.")
                at_home = self.trial.home if self.via_home else tcp
                self.emit(f"HOME {xyz(at_home)} -> PARK {xyz(self.trial.park)} mm in robot base. "
                          f"Turn {angle(at_home,self.trial.park):.2f} deg about TCP, then translate "
                          f"{1000*math.dist(at_home.position,self.trial.park.position):.1f} mm.")
                self.emit("Check empty gripper and clearance along the displayed route. "
                          "START + Enter authorizes " + ("travel via Home to Park" if self.via_home else "parking") +
                          (" and enabling drives." if mode == "DISABLED" else "."))
                self.prompt = True
                return pong
            if char not in ("\r", "\n") or self.typed != "START":
                return pong
            self.authorized = True
        if mode == "DISABLED":
            self.enable_requested = True
            return self.request("ENABLE")
        self.pre_start = flange
        return self.request("SMOOTH")

    def state(self, line, row, now, char=""):
        fields = line.split()
        if not self.park_verified or len(fields) != 11 or fields[:3] != ["PK", "STATE", str(self.seq+1)]:
            raise ValueError("Missing parking goals or invalid state sequence")
        self.seq += 1
        mode = fields[3]
        flange = list(map(float, fields[4:]))
        tcp = checked_pose(flange).compose(self.trial.tool)
        phase = self.trial.phase
        self.record(dict(seq=self.seq, time=now, phase=phase, mode=mode, tcp_base_m=vars(tcp)))
        pong = f"PONG {self.seq}"
        if phase == "START":
            return self.startup(tcp, flange, mode, now, char, pong)
        if mode != ("MOVING" if self.pending else "ACTIVE"):
            raise ValueError(f"Unexpected parking motion state {mode}")
        if self.pending:
            return pong
        if phase == "HOME_LINE":
            self.emit("HOME LINE | Moving to Home XYZ at fixed orientation")
            return self.request("ENTRY_LINE")
        if phase == "HOME_TURN":
            if math.dist(tcp.position, self.trial.home.position) > .002:
                raise ValueError("Home XYZ not reached before parking handoff")
            if self.entry_turns < self.entry_turns_needed or angle(tcp, self.trial.home) > .25:
                self.entry_turns += 1
                if self.entry_turns > 7:
                    raise ValueError("Home rotation did not converge")
                return self.request("ENTRY_TURN")
            self.home_observation = tcp
            return self.request("ENTRY_LOCK")
        if phase == "TURN":
            if math.dist(tcp.position, self.trial.home.position) > .002:
                raise ValueError("Outside Home XYZ during parking turn")
            if self.turns_left:
                return self.request("PARK_TURN")
            check_pose(tcp, RigidTransform(self.trial.home.position, self.trial.park.rotation),
                       2., .25, "Parking rotation incomplete")
            self.trial.phase = "LINE"
            self.emit("PARK LINE | Translating to saved XYZ at fixed orientation")
            return self.request("PARK_LINE")
        check_pose(tcp, self.trial.park, 2., .25, "Parking endpoint error")
        if phase == "LOCK":
            return self.request("PARK_LOCK")
        if phase != "VERIFY":
            raise ValueError("Unexpected park phase")
        self.trial.phase, self.final = "COMPLETE", tcp
        self.emit(f"PARK REACHED | measured TCP base mm {xyz(tcp)}")
        return "STOP"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", action="store_true", help="Operator-supervised return to station Home from the measured TCP")
    modes.add_argument("--fixture", action="store_true", help="Ubuntu simulated device")
    modes.add_argument("--preview", action="store_true", help="Show stored poses offline")
    parser.add_argument("--enable", action="store_true", help="Allow drive enable after START")
    parser.add_argument("--via-home", action="store_true",
                        help="Approach and verify Home before continuing to Park in one session")
    args = parser.parse_args(argv)
    trial = station()
    print(f"Base TCP mm | Station Home {xyz(trial.park)} | low work reference {xyz(trial.home)}")
    if args.preview:
        print("Measured entry: lift if needed, traverse, turn, descend to Home. At Home: verify only.")
        return 0
    tag = "live" if args.live else "fixture"
    root = ROOT / "artifacts/rizon_sessions"
    folder = root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_park_" + tag)
    folder.mkdir(parents=True)
    print("Folder:", folder, flush=True)
    guard = station_edit(root/"rizon_control_or_probe") if args.live else nullcontext()
    with guard, (folder/"console.log").open("x", encoding="utf8") as log, (folder/"states.jsonl").open("x", encoding="utf8") as states:
        if args.live:
            from tools.rizon_station_route import run_route
            result=run_route(folder/"home",allow_enable=args.enable)
            (folder/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
            return 0 if result["complete"] else 2
        def emit(message):
            print(message, flush=True)
            print(message, file=log, flush=True)
        operator = ParkOperator(trial, emit, lambda item: print(json.dumps(item, allow_nan=False), file=states),
                                allow_enable=args.enable, via_home=args.via_home)
        mode = "park-via-home" if args.via_home else "park-only"
        if args.fixture:
            mode += "-fixture"
        keys = console_keys(single_press=True) if args.live else nullcontext(fixture_keys(operator))
        emit("LIVE | Supervise empty tool. Esc / Ctrl+C requests stop." if args.live else "SIMULATED DEVICE")
        with keys as key:
            command = LAUNCH + mode + (" --enable" if args.enable else "")
            result = run_session([*ssh_command(guest_address()), command], operator, lambda _: None, key, emit)
        summary = {k: result[k] for k in ("complete", "status", "stop_reason", "phase", "start_confirmed")}
        summary.update(fixture=args.fixture, via_home=args.via_home,
                       observed_home_tcp_base=vars(operator.home_observation) if operator.home_observation else None,
                       home_turn_reference_tcp_base=vars(operator.pivot) if operator.pivot else None,
                       target_tcp_base=vars(trial.park),
                       measured_tcp_base=vars(operator.final) if operator.final else None,
                       joint_delta_deg=operator.joint_delta_deg)
        (folder/"result.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
        return 0 if result["complete"] else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        sys.exit(f"Park: {exc}")
