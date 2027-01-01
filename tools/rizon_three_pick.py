"""Motive preview, manual --pick, or an explicitly selected supervised --cycle A/B/C."""
import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rizon_check_target import read_target
from holosync.rizon_natnet import RizonBallNatNet
from holosync.rizon_model import check_model, model_report
from holosync.rizon_ots_session import ROOT as HAND_EYE, timestamp
from holosync.rizon_three_targets import lock_targets, match_targets
from holosync.rizon_three_pick import (Clearance, FourFingerOpening, LateralLimit, Trial, nearest_spacing_mm,
                                      projected, tcp_offset, vector_mm)
from holosync.rizon_tcp import verify_tcp
from holosync.rizon_orientation import JawOrientationDrift, Orientation, turn_plan
from holosync.rizon_home import PICK_BASE_RADIUS_MM, check_entry, home_geometry
from holosync.rizon_home_config import load_home
from holosync.rizon_grasp_height import load_grasp_height
from holosync.rizon_jaws import load_jaws
from holosync.spatial import RigidTransform, rotate
from holosync.stack9_wrench import WrenchLog, validate_wrench_trigger
from holosync.stack9_state_log import HostTiming, MotionAudit, MotionStateLog, current_audit
from holosync.station_init import DEFAULT_STATION, read_json, station_edit, write_json
from tools.check_rizon_grasp import load_chain
from tools.rizon_session import console_keys
from tools.rizon_vm import guest_address, ssh_command
from tools import stack9_link

PROMPTS = {
    "ENABLE": ("ENABLE", "may release brakes. Verify payload, clear workcell and local stop. START is separate"),
    "START": ("START", "verify clear route, tool, payload, parallel faces, empty jaws and local stop"),
    "HOME": ("HOME", "confirm EMPTY tool, no contact, clear vertical and overhead path, and clear rotation sweep"),
    "POWER": ("P", "DO1 HIGH may actuate the valve. Verify load supported and fingers clear"),
    "OPEN": ("O", "DO8 LOW opens jaws. Verify load supported and opening path clear"),
    "TURN": ("V", "confirm empty open jaws, OTS X edges, clear tool sweep and cable; rotate about flange"),
    "STAGE": ("H", "confirm vertical corridor; lower EMPTY tool to overhead travel height"),
    "ALIGN": ("A", "confirm clear overhead path and open jaws; align horizontally"),
    "DOWN": ("D", "one downward increment; check fingers, marker and table"),
    "GRIP": ("G", "confirm alignment and clearance; close DO8 HIGH"),
    "UP": ("U", "verify grip locally; raise 6 mm"),
    "BACK": ("B", "confirm raised cube; lower back to original support"),
    "RELEASE": ("R", "verify support; open DO8 LOW"),
    "CLEAR": ("T", "verify release and clearance; retreat vertically"),
    "FINISH": ("F", "verify cube on table; finish and stop"),
}
LAUNCH = stack9_link.LAUNCH
STACK9_HOME_FEATURE = "STACK9_HOME_V10"
STACK9_BATCH_FEATURE = "CAMERA_STACK_BATCH_V9"
STATION_HOME_FEATURE = "STATION_HOME_V2"
STATION_START_FEATURE = "STATION_START_V2"
WORK_ENTRY_FEATURE = "WORK_ENTRY_V2"
HOME_RECOVERY_FEATURE = "HOME_RECOVERY_V1"
STACK9_SPEED_NOTICE = ("Stack9 | Ubuntu local 200 Hz target | TCP translation up to 80 mm/s, low end 20 mm/s | "
                       "measured TCP speed limit 30-120 mm/s during translation, 15 mm/s otherwise once operational.")


class Operator:
    def __init__(self, trial, emit, record, *, allow_enable=False, record_trace=None, speed=1):
        self.trial, self.emit, self.record = trial, emit, record
        self.allow_enable = allow_enable
        self.confirmation = "START"
        self.enable_requested = self.enable_confirmed = False
        self.seq = 0
        self.pending = self.expected = self.auto = self.epoch = None
        self.history = deque(maxlen=7)
        self.prompt = False
        self.typed = ""
        self.blocked_until = 0.
        self.last_range = None
        self.last_frame = None
        self.switch_at = None
        self.start_checks = 0
        self.mode_switch_ms = None
        self.start_confirmed = False
        self.tool_verified_at_start = False
        self.reference = self.first_starting = self.pre_start = None
        self.record_trace = record_trace
        self.wrench_path = None
        self.trace_count = 0
        self.monitor_warnings = set()
        self.lock_notice = -math.inf
        self.lateral_fault = None
        self.orientation_fault = None
        self.cycle = getattr(trial,"cycle",False) is True
        if type(speed) is not int or speed not in (1,2) or (speed == 2 and not self.cycle):
            raise ValueError("Use speed 1, or speed 2 with --cycle only")
        self.speed = speed
        self.smooth = getattr(trial,"smooth",False) is True
        if self.smooth and (not self.cycle or speed != 2):
            raise ValueError("Smooth travel requires a 2x cycle")
        self.rate_reports = []
        self.locks = []
        self.ball_window = deque(maxlen=7)
        self.waiting_since = None
        self.wait_key = None
        self.descent_started = False

    def controller_stop_context(self):
        return dict(phase=self.trial.phase, last_host_seq=self.seq, pending_seq=self.pending,
                    pending_command=self.expected)

    def cycle_ready(self, phase, s, now):
        """Only check the table at unobstructed waypoints. Never infer jaw state from DO."""
        t = self.trial
        needed = ((phase == "DOWN" and not self.descent_started)
                  or phase == "FINISH" or (phase == "CLEAR" and t.cycle_clear_requires_ball()))
        if not needed:
            return True
        key = (t.letter,phase)
        if self.wait_key != key:
            self.wait_key,self.waiting_since = key,now
            self.ball_window.clear()
        reason = s["observation_issue"] or s["target_issue"]
        if s["epoch"] is not None and s["epoch"] != t.lock_evidence["tracking_epoch"]:
            raise ValueError(f"{t.letter} {phase}: OTS epoch changed since lock")
        # Before the first descent we need the selected target. After OPEN
        # compare only the three heights; XY and ordering are immaterial.
        evidence = s["ball"] if phase=="DOWN" else s["table_heights"]
        if not reason and (evidence is None or s["epoch"] is None):
            reason = "missing fresh top ball evidence"
        if not reason and phase=="DOWN" and not np.linalg.norm(evidence-t.ball) <= 2.5:
            reason = "no unique top ball at the locked descent position"
        if reason:
            self.ball_window.clear()
        else:
            self.ball_window.append((s["frame"],now,evidence))
        if now-self.waiting_since > 4.:
            raise ValueError(f"{t.letter} {phase}: table check timed out. {reason or 'unstable top ball'}. "
                             "No automatic retry or further motion.")
        values = list(self.ball_window)
        if (len(values) < 7 or now-values[0][1] < .15
                or any(a[0]>=b[0] or b[1]-a[1]>.12 for a,b in zip(values,values[1:]))
                or max(np.linalg.norm(v[2]-evidence,ord=2 if phase=="DOWN" else np.inf)
                       for v in values)>2.):
            if now-self.waiting_since >= .4 and now-self.lock_notice >= 1.:
                self.emit(f"WAIT TABLE | {t.letter} {phase} | {reason or 'checking seven fresh frames'}")
                self.lock_notice = now
            return False
        self.wait_key = None
        return True

    def lock_reference(self, line):
        if (self.switch_at is None or self.pending is None or self.start_checks != 3
                or self.reference is not None or self.trial.phase != "START" or self.mode_switch_ms is None):
            raise ValueError("Unexpected or repeated rotation reference")
        parts = line.split()[2:]
        data = dict(part.split("=",1) for part in parts)
        if (len(parts) != len(data) or data.get("start_seq") != str(self.pending)
                or data.get("sample_seq") != str(self.seq)):
            raise ValueError("Missing or mismatched rotation reference sequence")
        def read_pose(key):
            values = list(map(float,data[key].split(",")))
            if (len(values) != 7 or not all(map(math.isfinite,values)) or math.hypot(*values[:3]) <= 1.e-6
                    or abs(math.hypot(*values[3:])-1.) > .001):
                raise ValueError(f"Invalid reference pose {key}")
            return values
        def check(a,b,limit,deg):
            ra, rb = np.asarray(a[3:]), np.asarray(b[3:])
            if (math.dist(a[:3],b[:3]) > limit or
                    abs(ra @ rb) < math.cos(math.radians(deg*.5))*np.linalg.norm(ra)*np.linalg.norm(rb)):
                raise ValueError("Rotation reference outside verified switch bounds")
        poses = {k: read_pose(k) for k in ("tcp_m_xyzw","flange_m_xyzw","pre_tcp_m_xyzw","pre_flange_m_xyzw")}
        flange = poses["flange_m_xyzw"]
        if list(map(float,data["flange_xyz_m"].split(","))) != flange[:3]:
            raise ValueError("Inconsistent rotation reference coordinates")
        for name in ("tcp","flange"):
            key = name+"_m_xyzw"
            check(poses["pre_"+key],poses[key],.002,1.)
            shift = 1000*math.dist(poses["pre_"+key][:3],poses[key][:3])
            if not math.isclose(float(data[name+"_shift_mm"]),shift,abs_tol=1.e-6):
                raise ValueError("Inconsistent mode switch offset")
        check(self.pre_start,poses["pre_flange_m_xyzw"],.002,1.)
        check(self.first_starting,flange,.00065,.25)
        offsets = {}
        for prefix in ("pre_", ""):
            f, t = (poses[prefix+k+"_m_xyzw"] for k in ("flange", "tcp"))
            offset = RigidTransform(f[:3],f[3:]).inverse().compose(RigidTransform(t[:3],t[3:]))
            if not self.tool_verified_at_start:
                verify_tcp(self.trial.ref, offset)
            offsets[prefix+"T_flange_tcp"] = vars(offset)
        if self.trial.turn is not None and self.trial.home is None:
            locked = self.trial.base.compose(RigidTransform(flange[:3],flange[3:]))
            self.trial.turn.lock_origin(locked)
        self.reference = dict(start_seq=self.pending,sample_seq=self.seq,frame="rizon_base",
                              control_point_source="configured_tcp",
                              grasp_center_source="open_tip_center" if self.trial.grasp_height else "configured_tcp",
                              **offsets, **poses)
        if "q_rad" in data:
            joints=list(map(float,data["q_rad"].split(",")))
            if len(joints)!=7 or not all(map(math.isfinite,joints)):
                raise ValueError("Invalid seven-axis Home reference")
            self.reference["q_rad"]=joints
        if not self.tool_verified_at_start:
            self.emit(f"TCP VERIFIED | flange XYZ mm {vector_mm(offset.position).round(3)} before/after START")
        self.emit(line)

    def switching(self, line, now):
        if (self.pending is None or self.trial.phase != "START" or self.confirmation != "START"
                or self.switch_at is not None or line != f"PK SWITCH {self.pending}"
                or self.pre_start is None):
            raise ValueError("Unexpected mode switch")
        self.switch_at = now
        self.emit(line + " | changing control mode; waiting for fresh feedback. No IO or motion commands.")

    def done(self, line, now):
        fields = line.split()
        if len(fields) != 4 or self.pending is None or fields[2] != str(self.pending):
            raise ValueError("Unexpected guest completion")
        if self.confirmation == "ENABLE":
            if not self.enable_requested or fields[3] != "ENABLE":
                raise ValueError("Unexpected enable acknowledgement")
            self.enable_confirmed = True
            self.confirmation = "START"
            self.typed = ""
            self.prompt = False
            self.emit("Operational. Wait for a separate START prompt. STOP does not disable drives.")
        elif fields[3] == "ENABLE":
            raise ValueError("Unsolicited enable acknowledgement")
        else:
            if fields[3] == "START" and (self.switch_at is None or self.start_checks < 3):
                raise ValueError("START not verified after mode switch")
            if fields[3] == "START" and (self.reference is None or self.reference["sample_seq"] != self.seq):
                raise ValueError("Missing verified rotation reference")
            self.expected = self.trial.done(fields[3])
            if fields[3] == "OPEN" and self.trial.phase == "HOME" and not self.cycle:
                self.emit("OPEN write acknowledged. Visually confirm OPEN and EMPTY before typing HOME. "
                          "If still closed or the cube is caught, stop. No automatic Home.")
            if fields[3] == "START":
                self.start_confirmed = True
                self.switch_at = None
                self.typed = ""
            if fields[3] == "NEXT":
                self.descent_started = False
                self.auto = self.last_range = None
                self.emit(f"NEXT | Holding Home for a fresh lock. Next target {self.trial.letter}.")
            if fields[3] == "HOME_DONE":
                summary = self.trial.home_results[-1]
                self.emit(f"HOME REACHED | {summary['position_error_mm']:.3f} mm, "
                          f"{summary['angle_error_deg']:.3f} deg relative to stored TCP")
                if self.trial.phase == "ACQUIRE":
                    self.prompt = False
                    self.auto = self.last_range = None
                    self.typed = ""
                    self.emit("WAIT TARGETS | Holding Home. Need fresh A/B/C markers and EE. No IO.")
        self.pending = None
        self.history.clear()
        self.blocked_until = now + (.45 if fields[3] in ("OPEN","CLOSE","POWER") else .10)
        self.emit(line + (" | IO write only; inspect locally" if fields[3] in ("OPEN","CLOSE","POWER") else ""))

    def check_frame(self, row, now, mode):
        if not row or not row.get("pose"):
            raise ValueError((row or {}).get("tracking_issue") or "Missing or stale EE")
        if type(row["frame"]) is not int or type(row["tracking_epoch"]) is not int:
            raise ValueError("Invalid optical frame or epoch")
        # A malformed passive row must not poison the JSON state log.
        json.dumps((row["pose"], row["balls"]), allow_nan=False)
        if self.epoch is None:
            self.epoch = row["tracking_epoch"]
        if row["tracking_epoch"] != self.epoch:
            previous = self.epoch
            if self.pre_start is not None and row["tracking_epoch"] > previous:
                # Resume diagnostics from the next valid frame. This changes
                # neither the START anchor nor the robot stability window.
                self.epoch, self.last_frame = row["tracking_epoch"], row["frame"]
            raise ValueError(f"Motive tracking continuity lost at {mode} #{self.seq}: epoch {previous} -> {row['tracking_epoch']}")
        if self.last_frame is not None and row["frame"] <= self.last_frame:
            issue = "duplicate" if row["frame"] == self.last_frame else "backward"
            raise ValueError(f"Motive tracking continuity lost at {mode} #{self.seq}: "
                             f"{issue} frame {self.last_frame} -> {row['frame']}")
        if row.get("exposure_perf_s") is not None:
            age = now-row["exposure_perf_s"]
            if not -.01 <= age <= .12:
                raise ValueError(f"Motive tracking continuity lost at {mode} #{self.seq}: "
                                 f"frame {row['frame']} exposure age {1000*age:.1f} ms")
        self.last_frame = row["frame"]

    def state(self, line, row, now, char=""):
        fields = line.split()
        if len(fields) != 11 or int(fields[2]) != self.seq+1:
            raise ValueError("Unexpected state sequence")
        self.seq += 1
        mode = fields[3]
        t = self.trial
        if self.seq == 1 and self.allow_enable and t.phase == "START" and mode == "DISABLED":
            self.confirmation = "ENABLE"
        if self.confirmation == "ENABLE":
            required = "ENABLING" if self.pending else "DISABLED"
        elif self.pending and t.phase == "START":
            if self.switch_at is None:
                raise ValueError("Missing mode switch notification")
            required = "STARTING"
        else:
            required = "MOVING" if self.pending else ("IDLE" if t.phase == "START" else "ACTIVE")
        if mode != required:
            raise ValueError(f"Unexpected guest mode {mode}, expected {required}")
        pose = list(map(float, fields[4:]))
        if abs(math.hypot(*pose[3:])-1) > .001:
            raise ValueError("Invalid robot quaternion")
        flange = RigidTransform(pose[:3], pose[3:])
        locked = self.pre_start is not None
        issue = None
        try:
            self.check_frame(row, now, mode)
        except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
            if not locked:
                raise
            issue = str(exc)
            row = None
        if mode == "STARTING":
            if self.start_checks == 0:
                self.first_starting = pose
            self.start_checks += 1
        phase = self.confirmation if t.phase == "START" else t.phase
        pivot = self.reference["flange_m_xyzw"][:3] if self.reference is not None else None
        if isinstance(t.home_pivot, RigidTransform):
            pivot = t.base.inverse().point(t.home_pivot.position)
        pong = f"PONG {self.seq}"
        raw = row or {}
        record = dict(seq=self.seq, phase=phase, mode=mode, frame=raw.get("frame"), time=now,
                      transit_reference_mm=t.initial_height if phase=="ALIGN" else None,
                      target_letter=t.letter, cycle=self.cycle,
                      tracking_epoch=raw.get("tracking_epoch"),
                      control_source="rdk_start_anchor" if locked else "ots_preflight",
                      pivot_drift_mm=1000*math.dist(pose[:3],pivot) if pivot is not None else None,
                      flange=pose, ee=raw.get("pose"), balls=raw.get("balls",[]), tcp_verified=self.reference is not None)
        try:
            s = t.observe(row, flange, now)
        except LateralLimit as exc:
            # Preserve the failing frame in memory. Write it in result.json after the stop path.
            self.lateral_fault = dict(record, motion_seq=self.pending, **exc.sample)
            raise
        except JawOrientationDrift as exc:
            self.orientation_fault = dict(record, motion_seq=self.pending, **exc.sample)
            raise ValueError(f"{exc} | target={t.letter} phase={phase} sample={self.seq}") from exc
        visible = s.get("ball") is not None
        if s.get("home_geometry") is not None:
            record["home"] = {k:v for k,v in s["home_geometry"].items() if k.endswith(("_mm","_deg"))
                              and isinstance(v,float)}
            record["home_stage"] = t.route.stage if t.route else None
        issue = issue or s.get("observation_issue")
        conflict = s.get("target_issue")
        released = self.cycle and phase in ("CLEAR","FINISH")
        if released:
            record["sorted_ball_heights_above_cube_mm"] = (
                s["table_heights"].tolist() if s["table_heights"] is not None else None)
        if locked:
            for category, warning in (("ots",issue),("target",conflict)):
                if warning and category not in self.monitor_warnings:
                    self.monitor_warnings.add(category)
                    label = "CYCLE OBSERVATION" if self.cycle else "MONITOR ONLY"
                    self.emit(f"{label} | {warning}. Check clearance visually.")
        if t.grasp_height and "table_mm" in s:
            record.update(tcp_above_table_mm=s["table_mm"],
                          open_tip_center_ots_mm=s["tip"].tolist(),open_tip_above_table_mm=s["tip_mm"],
                          open_tip_planar_mm=s["tip_planar"],
                          above_contact_reference_mm=s["table_mm"]-t.grasp_height.contact_mm,
                          descent_height_error_mm=s["table_mm"]-t.grasp_height.descent_target_mm,
                          closing_height_error_mm=s["table_mm"]-t.grasp_height.target_mm)
        self.record(dict(record, height_mm=s["height"], tcp_ots_mm=s["grip"].tolist(),
                         rdk_tcp_ots_mm=s["prediction"].tolist() if "prediction" in s else None,
                         optical_tcp_ots_mm=s["optical_tcp"].tolist() if s.get("optical_tcp") is not None else None,
                         observation_issue=issue, target_issue=conflict,
                         target_ball_status="released" if released else "not_locked" if t.targets is None else
                            "conflict" if conflict else "observed" if visible else "unobserved",
                         target_ball_mm=s["ball"].tolist() if visible else None,
                         planar_mm=s["planar"], disagreement_mm=s["discrepancy"], angle_errors_deg=s["angles"]))
        if self.pending or now < self.blocked_until:
            return pong
        if phase == "ACQUIRE":
            if t.acquire(row,now,self.blocked_until):
                self.history.clear()
                self.prompt = False
                self.locks.append(dict(letter=t.letter,targets=t.targets,evidence=t.lock_evidence,
                                       turn_plan=t.turn.plan if t.turn else None))
                ordering = (f"increasing OTS {t.item['order_axis']}" if t.item["order_axis"]
                            else "matched remaining targets")
                self.emit(f"TARGETS LOCKED after HOME | {t.item['frames']} frames, "
                          f"{ordering} | selected {t.letter}. " +
                          ("Automatic cycle." if self.cycle else f"Verify before {PROMPTS[t.phase][0]}."))
                for item in t.targets:
                    name = "processed" if self.cycle and item["id"] < t.letter else item["id"]
                    self.emit(f"{name} center OTS mm {vector_mm(item['center_ots_m']).round(1)}")
            elif now-self.lock_notice >= 2.:
                self.emit(f"WAIT TARGETS | {t.acquisition.status} | Home hold, no gripper IO")
                self.lock_notice = now
            return pong
        self.history.append((s["time"], self.seq if locked else s["frame"], s["grip"],
                             t.can_grip(s) if phase in ("DOWN","GRIP") else False))
        if len(self.history) < 7 or self.history[-1][0]-self.history[0][0] < .15:
            return pong
        frames = [i[1] for i in self.history]
        if any(a >= b for a,b in zip(frames,frames[1:])):
            raise ValueError("Frozen or reordered control samples")
        if max(np.linalg.norm(s["grip"]-g) for _,_,g,_ in self.history) > 2.:
            self.prompt = False
            self.typed = ""
            return pong
        if self.expected is not None:
            if np.linalg.norm(self.expected-s["grip"]) > 2.5:
                raise ValueError("TCP did not reach the requested local increment")
            self.expected = None
        if phase == "DOWN" and t.grasp_height and t.can_grip(s):
            # Reached the band even if the preceding step was not the final one.
            # Consume no key on this transition. G must follow its own prompt.
            phase = t.phase = "GRIP"
            self.prompt = False
        if phase == "GRIP" and not t.can_grip(s):
            if t.grasp_height:
                low,high = t.grasp_height.tip_window_mm
                raise ValueError(
                    f"Outside grasp window: estimated open tip {s['tip_mm']:.3f} mm "
                    f"(required {low:g}..{high:g}), TCP {s['table_mm']:.3f} mm above table "
                    f"(minimum {t.grasp_height.extension_mm+low:.3f}, "
                    f"D target {t.grasp_height.descent_target_mm:.3f}). No close command.")
            raise ValueError(f"TCP height {s['height']:+.3f} mm outside grasp window. No close command.")
        if phase == "GRIP" and t.grasp_height and not all(item[3] for item in self.history):
            self.prompt = False
            return pong
        automatic = self.cycle and self.start_confirmed and phase not in ("START","ENABLE")
        if automatic and not self.cycle_ready(phase,s,now):
            return pong
        auto = self.auto == phase or automatic
        key, meaning = PROMPTS[phase]
        if phase == "CLEAR" and t.home is not None:
            meaning = "confirm cube RELEASED and clear vertical path and sweep back to the work reference"
        if t.turn and t.turn.tilt_only:
            if phase == "TURN":
                meaning = "verify open empty jaws and clear sweep; straighten only, no jaw yaw alignment"
            if phase == "DOWN":
                meaning = "verify BOTH fingers clear the cube edges and table; one downward step"
            if phase == "GRIP":
                meaning = "verify opposing face contact and clearance visually; close DO8 HIGH"
        if t.four_finger:
            if phase == "FINISH" and not self.cycle and t.home is not None:
                meaning = "verify cube on table, stop local trial. A separate START prompt follows for station Home"
            if phase in ("ENABLE","START","HOME") and t.targets is None and s["height"] < 68.:
                meaning = {"ENABLE":"may release brakes; check load supported, no preload and clear workspace",
                           "START":"check load supported, no preload, payload and local stop. P and O follow",
                           "HOME":"confirm OPEN and EMPTY, no pressure or snag, vertical exit and full Home path clear"}[phase]
            elif phase == "START":
                meaning = "verify load supported, payload, clear route and local stop. P and O follow"
            elif phase == "DOWN":
                meaning = ("one downward step; TCP height is NOT fingertip clearance. "
                           "Check all four fingers, table and marker before D")
            elif phase == "GRIP":
                meaning = "verify alignment, support and no table pressure or interference before closing DO8 HIGH"
        if phase == "START" and getattr(self, "cycle_work_start", False):
            # A fresh low-reference session following the same CLI batch's
            # verified station and work stops. No key injection or re-enable.
            from tools.rizon_home_first import near
            if (not self.cycle or not t.station_leg or self.allow_enable or self.start_confirmed
                    or not near(s["tcp"], t.home, .002, .35)):
                raise ValueError("Missing confirmed ABC working reference")
            self.cycle_work_start = False
            auto = True
        if not auto:
            if self.cycle and phase == "START":
                meaning = ("authorize automatic A/B/C incl. power, open and Home. Confirm EMPTY jaws, "
                           "no contact or snag, supported cubes, isolated clear cell and local stop ready")
            if phase == "BACK":
                meaning = "VISUAL ONLY: confirm cube actually lifted and is held securely before B lowers it"
            elif phase == "RELEASE":
                meaning = "VISUAL ONLY: confirm cube is supported on table before R opens the jaws"
            elif phase in ("DOWN","GRIP","UP"):
                meaning = "LOCKED POSITION: visually confirm cube and clearance; " + meaning
            if not self.prompt:
                if phase in ("DOWN","GRIP") and t.grasp_height:
                    low,high = t.grasp_height.tip_window_mm
                    self.emit(f"TCP above table {s['table_mm']:.2f} mm | D target {t.grasp_height.descent_target_mm:.2f} mm | "
                              f"open tip centre height {s['tip_mm']:+.2f} mm, lateral {s['tip_planar']:.2f} mm "
                              f"(estimate) | G at {low:g}..{high:g} mm tip height")
                if phase in ("HOME","CLEAR") and s.get("home_geometry") is not None:
                    g = s["home_geometry"]
                    if phase == "HOME" and t.targets is None and s["height"] < 68.:
                        self.emit("INITIAL VERTICAL EXIT | lift first, then traverse at height. "
                                  "Watch the cube. Stop immediately if it lifts or catches. No gripper IO.")
                    self.emit(f"HOME PREVIEW | vertical {g['rise_mm']:+.1f} mm, horizontal "
                              f"{g['horizontal_mm']:.1f} mm, rotation {g['angle_deg']:.2f} deg. No obstacle detection.")
                location = (f"{t.letter} | TCP planar {s['planar']:.1f} mm, height {s['height']:+.1f} mm"
                            if s["planar"] is not None else
                            f"Before target lock | TCP above table {s['table_mm']:.1f} mm")
                self.emit(f"{location} | "
                          f"{key}{' + Enter' if t.phase in ('START','HOME') else ''}: {meaning}")
                self.prompt = True
                return pong
            if t.phase in ("START","HOME"):
                if char == "\b":
                    self.typed = self.typed[:-1]
                elif char == "\r" and self.typed == key:
                    pass
                elif char in ("\r", "\n"):
                    return "STOP"
                elif char:
                    self.typed = (self.typed+char)[:7]
                    self.emit("Confirmation: " + self.typed)
                if char != "\r":
                    return pong
            elif char.upper() != key:
                return pong
        if phase in ("HOME","CLEAR") and t.home is not None:
            self.auto, self.last_range = phase, None
            self.typed = ""
        elif phase in ("TURN","STAGE","ALIGN","CLEAR"):
            if phase == "TURN":
                remaining = s["angles"][0]
            elif phase == "STAGE":
                remaining = s["height"]-95.
            else:
                if phase == "ALIGN":
                    remaining = s["tip_planar"] if t.grasp_height else s["planar"]
                else:
                    remaining = t.initial_height-s["height"]
            if self.auto == phase and self.last_range is not None and remaining > self.last_range-0.25 and remaining > (
                    .35 if phase == "TURN" else 1.8):
                raise ValueError("No progress on the commanded path")
            self.auto, self.last_range = phase, remaining
        else:
            self.auto = self.last_range = None
        if phase == "ENABLE":
            if self.enable_requested or not self.allow_enable:
                raise ValueError("Enable not permitted")
            self.enable_requested = True
            self.typed = ""
            action = "ENABLE"
        else:
            action = t.action(phase, now)
            if action == "START":
                self.pre_start = pose
                if self.cycle:
                    action = "SMOOTH" if self.smooth else "CYCLE2" if self.speed == 2 else "CYCLE"
                    self.emit("START | AUTO A/B/C. Power, open, Home and three low-lift attempts. Esc stops.")
                else:
                    self.emit("START | TCP anchor fixed. Wait for P and O before confirming HOME. "
                              "Cube lock follows HOME." if t.targets is None else
                              "START | Fixed targets and TCP anchor. RDK feedback only. OTS is diagnostic.")
            if automatic and phase == "DOWN" and action:
                self.descent_started = True
            if automatic and phase == "GRIP":
                self.emit(f"{t.letter} | Closing at TCP {s['table_mm']:.3f} mm above table, "
                          f"estimated tip {s['tip_mm']:.3f} mm. Next: 6 mm vertical lift.")
            if automatic and phase == "FINISH":
                self.emit(f"ATTEMPT {t.letter} COMPLETE | Home reached. "
                          f"Observed lift={t.lift_verified}, return={t.return_verified}. Grip unconfirmed.")
        self.prompt = False
        self.history.clear()
        if not action:
            return "STOP" if t.phase == "COMPLETE" else pong
        self.pending = self.seq
        op, _, args = action.partition(" ")
        result = f"{op} {self.seq}" + (" " + args if args else "")
        self.emit((f"AUTO {t.letter} | " if automatic else "") + f"{phase} | {result}")
        return result


def _mode_diagnostic(sample):
    """Compare guest monotonic stamps only. Reread latency is not the outage duration."""
    at = sample.get("guest_ns")

    def offset(stamp):
        if type(at) is int and type(stamp) is int:
            return stamp - at
        return None

    history = sample.get("mode_history")
    prior = next((row for row in reversed(history) if isinstance(row, dict)
                  and row.get("source") == "guard" and row.get("mode") is not None
                  and row.get("mode_read") is not False), {}) if isinstance(history, list) else {}
    reread = sample.get("status")
    if not isinstance(reread, dict):
        reread = {}
    # Where readiness is required, its guard precedes getMode(). Stack9
    # trajectory guards skip both checks. A missing mode is never IDLE.
    missing_mode = "not_read" if sample["reason"] == "not_operational" else "unavailable"
    switch = offset(sample.get("set_mode_return_guest_ns"))
    stop = offset(sample.get("stop_call_guest_ns"))
    stop_order = "unknown"
    if stop is not None:
        stop_order = "before_trigger" if stop < 0 else "at_or_after_trigger"
    elif "stop_call_guest_ns" in sample and sample["stop_call_guest_ns"] is None:
        stop_order = "not_called"
    return dict(last_guard_mode=prior.get("mode"), last_guard_offset_ns=offset(prior.get("guest_ns")),
                trigger_mode=sample["guard"].get("mode") or missing_mode,
                reread_mode=reread.get("mode") or "unavailable", reread_operational=reread.get("operational"),
                since_set_mode_return_ns=-switch if switch is not None else None,
                mode_reread_offset_ns=offset(sample.get("mode_reread_guest_ns")),
                operational_reread_offset_ns=offset(sample.get("operational_reread_guest_ns")),
                stop_call_offset_ns=stop, stop_order=stop_order)


def _controller_snapshot(sample, op):
    """Keep the failed guard and the subsequent, best-effort status read distinct."""
    reason = sample.get("reason")
    guard = sample.get("guard")
    timestamp = sample.get("guest_unix_ns")
    if (sample.get("capture_phase") != "before_stop" or type(timestamp) is not int or timestamp <= 0
            or not isinstance(guard, dict) or not isinstance(reason, str) or not reason):
        raise ValueError("Invalid pre-stop controller snapshot")
    if sample["event"] == "CONTROLLER_NOT_OPERATIONAL" and (
            reason != "not_operational" or guard.get("operational") is not False):
        raise ValueError("Invalid not-operational guard")
    if sample["event"] == "WRENCH_LIMIT":
        validate_wrench_trigger(sample)
    # The guest can return null fields if telemetry is unavailable. Reject
    # nonfinite values so a malformed trace cannot prevent writing the result.
    json.dumps(sample, allow_nan=False)
    seconds, nanoseconds = divmod(timestamp, 1_000_000_000)
    stamp = datetime.fromtimestamp(seconds, timezone.utc).replace(microsecond=nanoseconds//1000)
    result = dict(sample, captured_at_local=stamp.astimezone().isoformat(),
                  host_context=op.controller_stop_context())
    if reason in ("not_operational", "unexpected_robot_mode"):
        result["mode_diagnostic"] = _mode_diagnostic(sample)
    return result


def _stop_diagnostic(sample):
    """Keep the guest failure distinct from the trigger and the final receipt."""
    elapsed = sample.get("elapsed_ms")
    if (any(type(sample.get(k)) is not int or sample[k] < 0 for k in ("seq","polls","idle_streak"))
            or type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed < 0
            or type(sample.get("stop_returned")) is not bool
            or any(not isinstance(sample.get(k),str) or not sample[k] for k in ("outcome","phase"))
            or not isinstance(sample.get("error"),str)):
        raise ValueError("Invalid stop diagnostic")
    # Preserve all diagnostic fields and the full exception text in the JSON.
    json.dumps(sample, allow_nan=False)
    return sample


def _brake_tool_summary(rows):
    """Index diagnostic reads only. These never constitute an enable receipt."""
    mismatches = [r for r in rows if not r["tool_ok"]]
    # A later loss of readiness does not reopen the guest's brake interval.
    first_ready = next((i for i,r in enumerate(rows) if r["operational"]),len(rows))
    before_ready = sum(not r["tool_ok"] for r in rows[:first_ready])
    return dict(samples=len(rows), mismatches=len(mismatches),
                mismatches_before_ready=before_ready, mismatches_ready=len(mismatches)-before_ready,
                peak_position_error_mm=max(r["position_error_mm"] for r in rows),
                peak_rotation_error_deg=max(r["rotation_error_deg"] for r in rows),
                first_ready_sample_id=rows[first_ready]["sample_id"] if first_ready<len(rows) else None,
                last_mismatch=mismatches[-1] if mismatches else None,
                last_tool_ok=rows[-1]["tool_ok"])


def _stack9_state(line, received, previous_ns, tool, *, check_tool=True):
    """Read one atomic state. Only a measured, same-read q may anchor a twin.

    Guest steady-clock time pairs with the wrench trace; it is not comparable
    with the Windows monotonic receive time. Nonstationary packets have no JQ.
    """
    fields = line.split()
    if len(fields) < 11:
        raise ValueError("Incomplete Stack9 state")
    if fields[3] not in ("IDLE", "ACTIVE"):
        if len(fields) != 11:
            raise ValueError("Unexpected joint sample outside idle/active feedback")
        return line, None
    if len(fields) != 27 or fields[11] != "JQ":
        raise ValueError("Missing synchronized Stack9 joint feedback")
    stamp, seq = int(fields[12]), int(fields[2])
    joints, tcp = list(map(float,fields[13:20])), list(map(float,fields[20:]))
    if (seq <= 0 or not previous_ns < stamp <= 2**63-1
            or not all(map(math.isfinite, [received, *joints, *tcp]))
            or abs(math.hypot(*tcp[3:])-1.) > .001):
        raise ValueError("Invalid or repeated Stack9 joint feedback")
    flange = list(map(float,fields[4:11]))
    if not all(map(math.isfinite, flange)) or abs(math.hypot(*flange[3:])-1.) > .001:
        raise ValueError("Malformed Stack9 flange feedback")
    if check_tool:
        configured = RigidTransform(flange[:3],flange[3:]).compose(tool)
        actual = RigidTransform(tcp[:3],tcp[3:])
        if (math.dist(actual.position, configured.position) > .0001
                or abs(sum(x*y for x,y in zip(actual.rotation,configured.rotation))) < math.cos(math.radians(.05/2))):
            raise ValueError("Stack9 measured TCP does not agree with the configured tool")
    return " ".join(fields[:11]), dict(seq=seq, guest_ns=stamp, host_receive_perf_s=received,
                                      q_rad=joints, tcp_base_m_xyzw=tcp)


def _speed_trip(line):
    """Decode the guest's actual trip, not a derivative of a later logged pose."""
    fields = {}
    for token in line.split()[2:]:
        name, value = token.split("=", 1)
        if name in fields:
            raise ValueError("Repeated speed field")
        fields[name] = float(value)
    if (not all(math.isfinite(v) and v >= 0 for v in fields.values())
            or not fields["limit_mm_s"] or not fields["angular_limit_rad_s"]):
        raise ValueError("Invalid speed data")
    pairs = (("linear", "tcp_mm_s", "limit_mm_s"), ("angular", "angular_rad_s", "angular_limit_rad_s"))
    hits = [name for name, measured, limit in pairs if fields[measured] >= fields[limit]]
    # The guest prints seven significant digits. Do not infer a particular
    # component if the formatted values cannot explain the stop.
    return dict(readings=fields, at_or_above_reported_limit=hits,
                at_or_above_double_in_replay=[name for name, measured, limit in pairs
                                              if fields[measured] >= 2*fields[limit]])


def run_session(command, op, observe, key, emit):
    """One request/reply at a time. No buffered actions, no reconnect or automatic IO cleanup."""
    feature = getattr(op,"guest_feature","CYCLE_V4")
    audit = current_audit()
    timing = HostTiming(audit) if audit else None
    if audit and audit.failure:
        raise ValueError(audit.failure)
    station_task = feature in stack9_link.TASK_FEATURES.values()
    home_open = feature == stack9_link.OPEN_FEATURE
    routed = station_task or home_open or feature in (STATION_START_FEATURE, STATION_HOME_FEATURE, WORK_ENTRY_FEATURE, HOME_RECOVERY_FEATURE)
    stack9 = routed or feature in (STACK9_HOME_FEATURE, STACK9_BATCH_FEATURE)
    link = stack9_link.current()
    if station_task and not (link and link.single_nrt):
        raise ValueError("A station task requires the active Home-authorized Stack9 link")
    if home_open and not (link and link.open_at_home and link.number==1 and link.finished
                          and link.tool_verified_at_start and link.expected=={"station-open"}):
        raise ValueError("Opening requires this session's verified Home return")
    prior_joint_ns = link.last_joint_ns if link else 0
    if stack9:
        op.state_joint_sample = None
        # Tool approval belongs to this connection, never to a prior run.
        op.tool_verified_at_start = bool(link and link.tool_verified_at_start)
    parking = feature in ("PARK_ONLY_V1", "PARK_VIA_HOME_V1")
    keyboard = feature == "KEYBOARD_V1"
    stop_keys = ("\x1b","\x03"," ") if keyboard else ("\x1b","\x03")
    inbox = queue.Queue()
    interrupted = False
    def interrupt(*_):
        nonlocal interrupted
        interrupted = True
    pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                 bufsize=8192, creationflags=getattr(subprocess,"CREATE_NEW_PROCESS_GROUP",0))
    proc = link.open(command,feature,pipes) if link else subprocess.Popen(command,**pipes)
    wrench = WrenchLog(op.wrench_path) if stack9 and getattr(op, "wrench_path", None) else None
    old = signal.signal(signal.SIGINT, interrupt)
    def reader():
        try:
            for raw in proc.stdout:
                stamp = time.perf_counter()
                if stack9 and raw.startswith(b"PK WRENCH "):
                    # No key consumption, event deadline change or reply for telemetry.
                    if wrench is not None:
                        wrench.submit(stamp, raw[len(b"PK WRENCH "):])
                    continue
                inbox.put((stamp,raw.decode("utf8","replace").strip()))
                if link and raw.startswith(b"PK END "):
                    # Leave the same stream open for the next logical segment.
                    break
        finally:
            inbox.put(None)
    stream_thread = threading.Thread(target=reader, daemon=True)
    stream_thread.start()
    stopping = error = False
    reason = None
    following_fault = None
    controller_status_before_stop = None
    stop_diagnostic = None
    speed_trip = None
    host_timeout = None
    brake_release_report = None
    brake_tools = []
    queued = None
    status, ready, cycle_feature = "unconfirmed", False, False
    deadline = time.perf_counter()+25
    def send(msg):
        if timing:
            timing.sending(msg)
        proc.stdin.write((msg+"\n").encode("ascii"))
        if timing:
            timing.mark("pipe_write_ms")
        proc.stdin.flush()
        if timing:
            timing.mark("pipe_flush_ms")
    def stop(message):
        nonlocal stopping, deadline, reason
        if not stopping:
            reason = reason or message
            stopping = True
            deadline = time.perf_counter()+9
            try:
                send("STOP")
            except OSError:
                pass
            emit("STOP requested. " + message)
    try:
        if link and link.negotiated:
            link.begin(send)
        while True:
            if timing:
                timing.end()
                if audit.failure and not stopping:
                    error = True
                    stop(audit.failure)
            now = time.perf_counter()
            if now > deadline:
                if stopping:
                    break
                stop("Mode switch timeout" if op.switch_at is not None and not op.start_checks else "Guest timeout")
                error = True
            try:
                entry = inbox.get(timeout=.015)
            except queue.Empty:
                entry = ()
            if timing and entry:
                timing.begin(*entry)
            char = ""
            confirmation_mismatch = False
            if not stopping:
                # Consume key-downs while busy; never defer a key to the next prompt.
                for _ in range(32):
                    c = key()
                    if not c:
                        break
                    token = "HOME" if op.trial.phase == "HOME" else op.confirmation
                    typing = op.trial.phase in ("START","HOME") and op.prompt
                    if c in stop_keys or (c in ("\r","\n") and
                            (not typing or op.typed != token)):
                        if (feature == STACK9_HOME_FEATURE and typing and c in ("\r","\n")
                                and token == "START" and op.typed):
                            confirmation_mismatch = True
                        interrupted = True
                    elif typing and c not in ("\r","\n"):
                        op.typed = op.typed[:-1] if c == "\b" else (op.typed+c)[:7]
                        emit("Confirmation: " + op.typed)
                    elif op.prompt and not queued:
                        queued = (c, time.perf_counter(), op.trial.phase)
                if interrupted:
                    stop("Stack9 confirmation mismatch. Expected START. No Home command sent."
                         if confirmation_mismatch else "Operator stop")
            if entry is None:
                if link and not link.negotiated and not interrupted and not reason:
                    error = True
                    stop(f"No {stack9_link.VERSION} handshake. Check SSH and the Ubuntu guest installation. No fallback.")
                break
            if not entry:
                continue
            received, line = entry
            if timing:
                timing.mark("keyboard_ms")
            if link and not link.negotiated:
                if line == stack9_link.HELLO and not stopping and not interrupted:
                    link.negotiated = True
                    emit(line)
                    link.begin(send)
                elif line.startswith("PK "):
                    error = True
                    stop(f"Missing {stack9_link.VERSION} handshake. Update the Ubuntu guest. No fallback.")
                else:
                    emit(line)
                continue
            if link and line.startswith("PK END "):
                try:
                    link.end(line,status)
                except ValueError as exc:
                    error = True
                    reason = str(exc)
                break
            if link and line.startswith("PK PERSISTENT"):
                error = True
                stop("Repeated Stack9 handshake")
                continue
            if line.startswith("PK SPEED_LIMIT "):
                # Keep the trip even when the Windows deadline already sent STOP.
                # Never send a heartbeat, reset a deadline or authorize motion here.
                error = True
                stop("Guest speed limit")
                if speed_trip is None:
                    speed_trip = dict(raw=line, host_receive_perf_s=received, last_host_seq=op.seq)
                    try:
                        speed_trip.update(_speed_trip(line))
                    except (KeyError, ValueError, OverflowError) as exc:
                        speed_trip["parse_error"] = str(exc)
                emit(line)
                continue
            if (routed or feature == STACK9_HOME_FEATURE) and line.startswith("PK BRAKE_RELEASE "):
                # Emitted after finish(), including when Windows requested STOP.
                # Diagnostic only. Never use a summary to authorize motion.
                brake_release_report = line
                emit(line)
                continue
            if line.startswith("PK TRACE "):
                # Diagnostics are flushed after guest stop, even if Windows
                # requested it. Never let a bad trace hide the stop response.
                try:
                    sample = json.loads(line[len("PK TRACE "):])
                    if sample.get("event") == "STOP_DIAGNOSTIC":
                        error = True
                        if stop_diagnostic is not None:
                            raise ValueError("Repeated stop diagnostic")
                        stop_diagnostic = _stop_diagnostic(sample)
                        summary = f"STOP failed | {sample['phase']} {sample['outcome']}"
                        if not reason or reason == "Trial complete":
                            reason = summary
                        detail = json.dumps(sample["error"],ensure_ascii=True)[:160] if sample["error"] else ""
                        emit(f"{summary} | {sample['elapsed_ms']:.1f} ms {detail}".rstrip())
                    if (routed or feature == STACK9_HOME_FEATURE) and sample.get("event") == "BRAKE_TOOL_SAMPLE":
                        if (len(brake_tools) >= 1024 or type(sample.get("tool_ok")) is not bool
                                or type(sample.get("operational")) is not bool
                                or type(sample.get("sample_id")) is not int or sample["sample_id"] <= 0
                                or any(type(sample.get(k)) not in (int,float) or not math.isfinite(sample[k])
                                       or sample[k] < 0 for k in ("position_error_mm","rotation_error_deg"))):
                            raise ValueError("Invalid brake tool trace")
                        json.dumps(sample, allow_nan=False)
                        brake_tools.append(sample)
                    if (sample.get("event") in ("CONTROLLER_NOT_OPERATIONAL", "CONTROLLER_STATUS_ERROR", "WRENCH_LIMIT")
                            and controller_status_before_stop is None):
                        controller_status_before_stop = _controller_snapshot(sample, op)
                        error = True
                        detail = "not operational" if sample["reason"] == "not_operational" else sample["reason"]
                        if sample["reason"] == "not_operational":
                            diag = controller_status_before_stop["mode_diagnostic"]
                            detail += (f" | mode={diag['trigger_mode']} reread={diag['reread_mode']}"
                                       f" operational={diag['reread_operational']}")
                            if diag["since_set_mode_return_ns"] is not None:
                                detail += f" since_setMode={diag['since_set_mode_return_ns']/1e6:.1f}ms"
                        if sample["event"] == "WRENCH_LIMIT":
                            hit = "+".join(k for k in ("force", "torque") if sample[k+"_limit_hit"])
                            detail = (f"{hit} limit | F={sample['force_N']:.3f}/{sample['force_limit_N']:g} N "
                                      f"T={sample['torque_Nm']:.3f}/{sample['torque_limit_Nm']:g} Nm "
                                      f"sample={sample['sample_id']}")
                        if detail == "unexpected_robot_mode":
                            guard = sample["guard"]
                            detail += f" | expected={guard.get('expected_mode')} observed={guard.get('mode')}"
                            if isinstance(sample.get("status"), dict):
                                detail += f" reread={sample['status'].get('mode') or 'unavailable'}"
                        emit(f"Controller {detail} at {controller_status_before_stop['captured_at_local']}"
                             " | see controller_status_before_stop in the session result")
                    if sample.get("event") == "TCP_FOLLOWING_LIMIT":
                        following_fault = sample
                        error = True
                        emit(f"TCP FOLLOWING | {sample['read_phase']} sample={sample['seq']} "
                             f"motion={sample['motion_seq']} {sample['reference_kind']}={sample['reference_seq']} "
                             f"error={sample['tcp_mm']:.4f} mm, {sample['tcp_deg']:.4f} deg")
                    if sample.get("event") == "STACK_ORIENTATION_LIMIT":
                        error = True
                        op.orientation_fault = sample
                        tracking = "unavailable" if sample.get("tcp_deg") is None else f"{sample['tcp_deg']:.4f} deg"
                        emit(f"STACK ORIENTATION | nominal error {sample['nominal_error_deg']:.4f} deg "
                             f"(limit {sample['limit_deg']:g} deg) | last command error {tracking}")
                    if op.record_trace is not None:
                        op.record_trace(sample)
                    op.trace_count += 1
                except (ValueError,TypeError,OSError,KeyError,AttributeError,OverflowError,RecursionError) as exc:
                    error = True
                    emit(f"Pose trace recording failed: {exc}")
                continue
            if line in ("PK STOP_CONFIRMED","PK NOT_STARTED","PK STOP_UNCONFIRMED"):
                if link and status != "unconfirmed":
                    error = True
                    reason = "Conflicting or repeated Stack9 stop receipt"
                    emit(reason)
                    continue
                status = line.split()[1]
                emit(line)
                stopping = True
                deadline = time.perf_counter()+6
            elif line.startswith("PK ERROR"):
                emit(line)
                reason = line
                if line.startswith("PK ERROR not_operational"):
                    emit("Check the pendant, mode and drive readiness. No automatic enable.")
                error = True
                stop("Guest error")
            elif stopping:
                continue
            elif line == "PK READY HOME_V2" and not ready:
                ready = True
                emit(line)
                deadline = time.perf_counter()+2
            elif line.startswith("PK FEATURE"):
                if line != "PK FEATURE "+feature or not ready or cycle_feature or op.seq:
                    error = True
                    stop(f"Expected one PK FEATURE {feature} before Stack9 startup" if stack9
                         else "Invalid or out-of-order cycle capability")
                else:
                    cycle_feature = True
                    emit(line)
            elif line.startswith(("PK HOME_TCP ","PK ROUTE ","PK PARK_TCP ","PK PARK_JOINTS ","PK PARK_PIVOT ")):
                try:
                    if not cycle_feature:
                        raise ValueError("Station data before capability check")
                    if line.startswith("PK ROUTE ") and routed and not home_open:
                        op.route_step(line)
                    elif line.startswith("PK HOME_TCP ") and (feature in ("HOME_FIRST_V2", STACK9_HOME_FEATURE) or parking or routed):
                        op.home_goal(line)
                    elif line.startswith("PK PARK_TCP ") and parking:
                        op.park_goal(line)
                    elif line.startswith("PK PARK_JOINTS ") and parking:
                        op.park_joints(line)
                    elif line.startswith("PK PARK_PIVOT ") and feature == "PARK_VIA_HOME_V1":
                        op.park_pivot(line)
                    else:
                        raise ValueError("Unexpected guest station data")
                except (ValueError,IndexError) as exc:
                    error=True
                    stop(str(exc))
            elif line.startswith("PK READY"):
                error = True
                stop("Incompatible or repeated guest READY. HOME_V2 required.")
            elif line.startswith(("PK STATE ","PK DONE ","PK SWITCH ","PK MODE_MS ","PK REFERENCE ")):
                try:
                    handling = time.perf_counter()
                    if timing:
                        timing.mark("dispatch_ms")
                    if not ready or handling-received > .1:
                        if ready and handling-received > .1:
                            host_timeout = dict(event=line.split()[1], limit_ms=100,
                                                queue_ms=(handling-received)*1000, last_host_seq=op.seq)
                        raise ValueError("Stale or unsolicited guest event")
                    if not cycle_feature:
                        raise ValueError(f"Incompatible guest: {feature} required before ENABLE or START")
                    if home_open and not line.startswith(("PK STATE ","PK DONE ")):
                        raise ValueError("Unexpected motion event during idle Home opening")
                    if line.startswith("PK REFERENCE "):
                        op.lock_reference(line)
                        if timing:
                            timing.mark("lock_reference_ms")
                        continue
                    if line.startswith("PK SWITCH "):
                        op.switching(line, received)
                        if timing:
                            timing.mark("switch_ms")
                        deadline = received + 5.
                        continue
                    if line.startswith("PK MODE_MS "):
                        if op.switch_at is None or op.mode_switch_ms is not None:
                            raise ValueError("Unexpected mode duration")
                        op.mode_switch_ms = int(line.split()[2])
                        emit(line)
                        if not 0 <= op.mode_switch_ms < 5000:
                            raise ValueError("Mode switch timeout")
                        continue
                    deadline = received+2
                    if line.startswith("PK DONE "):
                        op.done(line, time.perf_counter())
                        if timing:
                            timing.mark("done_ms")
                        continue
                    if queued:
                        c, stamp, phase = queued
                        queued = None
                        if phase == op.trial.phase and op.prompt and time.perf_counter()-stamp <= .10:
                            char = c
                    if stack9:
                        op.state_joint_sample = None
                        line, sample = _stack9_state(line, received, prior_joint_ns, op.trial.tool,
                                                    check_tool=not op.tool_verified_at_start)
                        if timing:
                            timing.mark("decode_ms")
                        if sample is not None:
                            prior_joint_ns = sample["guest_ns"]
                            op.state_joint_sample = sample
                            if link:
                                if not op.tool_verified_at_start:
                                    emit("TCP VERIFIED | fixed tool at Stack9 connection startup")
                                    link.tool_verified_at_start = op.tool_verified_at_start = True
                                link.last_joint_ns = prior_joint_ns
                                if link.on_sample is not None:
                                    link.on_sample(sample)
                    if timing:
                        timing.mark("arm_sample_ms")
                    try:
                        row = observe(line)
                    except (OSError, RuntimeError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
                        if op.pre_start is None:
                            raise
                        row = {"tracking_issue": f"Optical read error: {exc}"}
                    if timing:
                        timing.mark("observe_ms")
                    state_start = time.perf_counter()
                    reply = op.state(line,row,state_start,char)
                    state_end = time.perf_counter()
                    if timing:
                        timing.mark("state_ms")
                    if reply != "STOP" and not reply.startswith("PONG "):
                        # A stop key received while processing or logging the
                        # state must win over any queued actuator command.
                        for _ in range(32):
                            late_key = key()
                            if not late_key:
                                break
                            if late_key in stop_keys or late_key in ("\r","\n"):
                                interrupted = True
                                break
                    if timing:
                        timing.mark("final_check_ms")
                    if interrupted:
                        stop("Operator stop")
                    elif audit and audit.failure:
                        error = True
                        stop(audit.failure)
                    elif (reply_at := time.perf_counter())-received > .12:
                        error = True
                        stop("Late host response. No further command.")
                        host_timeout = dict(event="STATE", limit_ms=120, last_host_seq=op.seq,
                                            mode=line.split()[3], host_receive_perf_s=received,
                                            queue_ms=(handling-received)*1000,
                                            decode_observe_ms=(state_start-handling)*1000,
                                            state_ms=(state_end-state_start)*1000,
                                            final_check_ms=(reply_at-state_end)*1000,
                                            total_ms=(reply_at-received)*1000)
                    elif reply=="STOP":
                        if ((feature == STACK9_BATCH_FEATURE or station_task) and op.trial.phase == "HANDOFF_STOP"
                                and getattr(op, "handoff_reason", None)):
                            stop(op.handoff_reason)
                        else:
                            stop("Trial complete" if op.trial.phase=="COMPLETE" else "Operator stop")
                    else:
                        send(reply)
                except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
                    error = True
                    stop(str(exc))
            elif line.startswith("PK RATE "):
                op.rate_reports.append(line)
                emit(line)
            else:
                emit(line)
    finally:
        try:
            if not stopping:
                stop("Closing")
            if timing:
                timing.end()
            if link:
                if link.exit_code is None:
                    error = True
                    reason = reason or f"No {stack9_link.VERSION} END receipt. Verify the Ubuntu installation and controller."
                    emit(reason)
                    link.close()
                stream_thread.join(timeout=1.)
                exit_code = link.exit_code
                if stream_thread.is_alive():
                    error = True
                    reason = "Persistent segment reader did not stop"
            else:
                try:
                    proc.stdin.close()
                except OSError:
                    # A peer that already reported an error can exit before reading STOP.
                    pass
                try:
                    proc.wait(timeout=9)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                proc.stdout.close()
                exit_code = proc.returncode
        finally:
            if wrench is not None:
                wrench_log = wrench.close()
            signal.signal(signal.SIGINT, old)
    state_log = op.record.finish() if isinstance(getattr(op,"record",None),MotionStateLog) else None
    if state_log and state_log["error"]:
        error = True
        if not reason or reason == "Trial complete":
            reason = state_log["error"]
        emit("State log incomplete | " + state_log["error"])
    ok = (status == "STOP_CONFIRMED" and not error and not interrupted
          and exit_code == 0 and op.trial.phase == "COMPLETE")
    if routed or feature == STACK9_HOME_FEATURE:
        if reason == "PK ERROR not_stationary" and op.enable_requested and not op.enable_confirmed:
            emit("Stack9 | Stationary check failed during drive enable. No Home command sent.")
        if status == "STOP_UNCONFIRMED":
            emit("STOP UNCONFIRMED | Verify standstill and drive state locally before any further operation.")
    if op.cycle and getattr(op.trial, "station_leg", False):
        ok = bool(ok and reason == "Trial complete" and op.start_confirmed and cycle_feature
                  and op.pending is None and op.expected is None and controller_status_before_stop is None
                  and following_fault is None and op.trial.released_at_work()
                  and [lock["letter"] for lock in op.locks] == [op.trial.letter])
        emit(f"ABC {op.trial.letter} | {'verified working stop' if ok else 'incomplete'} | {status}")
    elif op.cycle:
        ok = ok and [r["letter"] for r in op.trial.cycle_results] == list("ABC") and len(op.trial.home_results)==4
        emit(f"AUTO A/B/C | {len(op.trial.cycle_results)}/3 attempts returned Home. "
             "No physical grip confirmation.")
    if keyboard:
        ok = (status=="STOP_CONFIRMED" and exit_code==0 and not error
              and reason=="Operator stop" and op.start_confirmed)
        emit(f"Keyboard session | {status} | No automatic return or IO reset.")
    elif feature == "INWARD_V2":
        emit(f"Inward move {'complete' if ok else 'incomplete'} | {status} | No gripper IO or automatic return.")
    elif parking:
        emit(f"Park {'complete' if ok else 'incomplete'} | {status}")
    else:
        emit(f"Trial {'complete' if ok else 'incomplete'} | {status} | verify tool and cube locally. No IO reset.")
    result = dict(complete=ok, status=status, exit_code=exit_code, phase=op.trial.phase,
                cycle=op.cycle, travel_speed_multiplier=op.speed, smooth=op.smooth,
                guest_rate_reports=op.rate_reports,
                attempts=op.trial.cycle_results if op.cycle else [],
                current_letter=op.trial.letter if op.cycle else None,
                home_returns=op.trial.home_results if isinstance(op.trial,Trial) else [],
                following_fault=following_fault, lateral_fault=op.lateral_fault, orientation_fault=op.orientation_fault,
                reference=op.reference, pose_trace_samples=op.trace_count,
                control_anchor=op.trial.control_anchor if op.pre_start is not None else None,
                start_confirmed=op.start_confirmed, mode_switch_ms=op.mode_switch_ms, start_checks=op.start_checks,
                stop_reason=reason, enable_requested=op.enable_requested, enable_confirmed=op.enable_confirmed,
                observed_lift=op.trial.lift_verified, operator_confirmed_lift=op.trial.lift_confirmed,
                observed_return=op.trial.return_verified, operator_confirmed_return=op.trial.placed and not op.cycle)
    if stack9:
        if (feature == STACK9_BATCH_FEATURE or station_task) and op.trial.phase == "HANDOFF_STOP":
            idle_review = bool(link and not op.start_confirmed
                               and getattr(op,"idle_review_proven",lambda:False)())
            result["clean_handoff_stop"] = bool(
                status == "STOP_CONFIRMED" and exit_code == 0 and not error and not interrupted
                and cycle_feature and (op.start_confirmed or idle_review) and not op.pending and op.expected is None
                and reason and reason == op.handoff_reason and controller_status_before_stop is None
                and following_fault is None)
        # Only the state that supplied STOP may anchor the receipt. It is
        # ACTIVE for motion or IDLE for a stationary VERIFY_HOME.
        if ok or result.get("clean_handoff_stop"):
            sample = op.state_joint_sample
            if sample is not None and sample["seq"] == op.seq:
                result["home_joint_sample"] = sample
                if not op.start_confirmed and result.get("clean_handoff_stop"):
                    result["idle_review_confirmed"] = True
            else:
                result.update(complete=False, clean_handoff_stop=False,
                              stop_reason="Missing final Stack9 Home joint sample")
        # The guest fixes the Stack9 translation profile. The legacy three-pick
        # cycle speed flag does not select it. An incompatible guest has no profile.
        result.update(guest_feature=feature if cycle_feature else None,
                      travel_speed_multiplier=4 if cycle_feature else None,
                      cruise_mm_s=80 if cycle_feature else None,
                      near_table_mm_s=20 if cycle_feature else None,
                      translation_target_hz=200 if cycle_feature else None,
                      translation_speed_limit_range_mm_s=[30, 120] if cycle_feature else None,
                      smooth=True if cycle_feature else None)
        if cycle_feature and feature==HOME_RECOVERY_FEATURE:
            # The recovery segment is at most 3 mm over a pair of 0.5 s ramps.
            result.update(cruise_mm_s=None,near_table_mm_s=None,travel_speed_multiplier=None,
                          recovery_peak_bound_mm_s=6.,translation_speed_limit_range_mm_s=[15,15])
    if state_log:
        result["state_log"] = state_log
    if speed_trip is not None:
        result["speed_trip"] = speed_trip
    if host_timeout is not None:
        result["host_timeout"] = host_timeout
    if controller_status_before_stop is not None:
        result["controller_status_before_stop"] = controller_status_before_stop
    if stop_diagnostic is not None:
        result["stop_diagnostic"] = stop_diagnostic
    if brake_release_report is not None:
        result["brake_release_report"] = brake_release_report
    if brake_tools:
        result["brake_tool_check"] = _brake_tool_summary(brake_tools)
        if not ok and result["brake_tool_check"]["mismatches"]:
            check = result["brake_tool_check"]
            emit(f"Brake tool | mismatches before ready={check['mismatches_before_ready']} "
                 f"from first ready={check['mismatches_ready']} | peak {check['peak_position_error_mm']:.3f} mm "
                 f"{check['peak_rotation_error_deg']:.4f} deg | see brake_tool_check")
    if wrench is not None:
        result["wrench_log"] = wrench_log
        if wrench_log["errors"] or wrench_log["dropped"] or wrench_log["missing_ids"]:
            emit(f"Wrench log incomplete | saved {wrench_log['samples']}/{wrench_log['received']} "
                 f"| missing IDs {wrench_log['missing_ids']} | see wrench_log in session result")
    if home_open:
        result.update(travel_speed_multiplier=None,cruise_mm_s=None,near_table_mm_s=None,
                      translation_target_hz=None,translation_speed_limit_range_mm_s=None,smooth=False,
                      acknowledged=op.acknowledged, physical_open_verified=False)
        if not (cycle_feature and op.acknowledged==["HOME_POWER","HOME_OPEN"] and not op.pending
                and reason=="Trial complete" and controller_status_before_stop is None
                and following_fault is None and not op.start_confirmed and op.mode_switch_ms is None):
            result["complete"]=False
    if station_task:
        op.annotate_task(result)
    if audit:
        result["host_timing"] = timing.summary()
        result["motion_audit"] = report = audit.finish()
        if report["error"]:
            result.update(complete=False, clean_handoff_stop=False)
            result.pop("home_joint_sample", None)
            result.pop("idle_review_confirmed", None)
            if not result["stop_reason"] or result["stop_reason"] == "Trial complete":
                result["stop_reason"] = report["error"]
            print("Motion audit incomplete | " + report["error"], flush=True)
    if link:
        link.receipt(result)
    return result


def wait_for_ee(source,ref,emit,timeout=15.,*,preview=False):
    """Before the VM connection, require only a fresh, identified tool body."""
    start = time.perf_counter()
    emit("Waiting for Rizon4_EE only." + ("" if preview else " A/B/C will be acquired after HOME_DONE."))
    while time.perf_counter()-start < timeout:
        row = source.latest()
        if row and row.get("pose") and 0 <= time.perf_counter()-row["host_receive_perf_s"] <= .10:
            check_model(ref,row)
            return row
        time.sleep(.01)
    raise ValueError("No tracked tool body for Home. " + source.diagnostic())


def finish_manual_pick(result, folder, emit):
    """The legacy F stops the local trial. Only a separate START permits the longer trip."""
    from tools.rizon_three_cycle import _clean
    from tools.rizon_station_route import poses, run_route, verified_route
    if not result.get("complete"):
        return result
    if (not _clean(result) or not result.get("operator_confirmed_return")
            or [r["phase"] for r in result.get("home_returns",[])] != ["HOME","CLEAR"]
            or result.get("lateral_fault") or result.get("orientation_fault")):
        return dict(result,complete=False,stop_reason="No clean local release and return receipt")
    p = poses()
    emit("LOCAL STOP CONFIRMED | Check empty open tool and full route. Separate START for station Home.")
    receipt = run_route(folder/"station_home", initial=False)
    ok = verified_route(receipt, folder/"station_home", p, False) and receipt.get("origin")=="low"
    return dict(result,complete=ok,station_home=receipt,status=receipt["status"],
                stop_reason=receipt.get("stop_reason") if ok else "Station Home not confirmed")


def station_preview(row,ref,fit,station,emit):
    """Diagnostic OTS estimate only. All live route checks use RDK feedback."""
    from tools.rizon_home_first import angle
    from tools.rizon_station_route import origin, route
    if (not row or not row.get("pose")
            or not 0 <= time.perf_counter()-row["host_receive_perf_s"] <= .10):
        emit("Waiting for fresh Rizon4_EE")
        return None
    check_model(ref,row)
    base = RigidTransform(**fit["ots_from_robot"]).inverse()
    flange = RigidTransform(**row["pose"]).compose(RigidTransform(**fit["flange_from_marker"]).inverse())
    tcp = base.compose(flange).compose(RigidTransform(tcp_offset(ref),ref["rotation_in_flange"]))
    report = dict(estimated_tcp_base=vars(tcp), station_home_base=vars(station.home),
                  distance_mm=1000*math.dist(tcp.position,station.home.position),
                  rotation_deg=angle(tcp,station.home), diagnostic_only=True)
    try:
        source=origin(station,tcp,False,initial=True)
        steps=route(station,tcp,False,measured=source=="measured")
        if source=="measured":
            from holosync.home_recovery_geometry import check_entry_path
            report["geometry"]=check_entry_path(tcp,steps)
        report.update(origin=source,steps=[k for k,_ in steps])
    except ValueError as exc:
        report.update(origin=None, reason=str(exc))
    emit(f"OTS ESTIMATE | to station Home {report['distance_mm']:.2f} mm, {report['rotation_deg']:.2f} deg | "
         + (" -> ".join(report["steps"]) if report["origin"] else report["reason"]))
    return report


def staging(row, ref, fit, table, targets, emit, *, detail=True, jaw_axis=None, plans=None,
            tilt_only=False, clearance=None, home=None, grasp_height=None):
    if row:
        check_model(ref, row)
    if (not row or not row.get("pose")
            or not 0 <= time.perf_counter()-row["host_receive_perf_s"] <= .10
            or (targets is not None and any(v is None for v in match_targets(row, targets, gate_mm=2.5).values()))):
        emit("BLOCKED | Waiting for fresh EE" if targets is None else
             "BLOCKED | EE or top markers not tracked at the locked locations")
        return set()
    ee = RigidTransform(**row["pose"])
    flange = ee.compose(RigidTransform(**fit["flange_from_marker"]).inverse())
    tcp_m = tcp_offset(ref)
    grip = vector_mm(flange.point(tcp_m))
    base = RigidTransform(**fit["ots_from_robot"]).inverse()
    normal = np.array(table["normal_ots"])
    down = -float(np.dot(rotate(flange.rotation,[0,0,1]),normal))
    tilt = math.degrees(math.acos(np.clip(down,-1,1)))
    ready = set()
    height = (float((grip-vector_mm(targets[0]["center_ots_m"])) @ normal) if targets is not None
              else float((grip-table["points_ots_mm"][0]) @ normal)-table["side_mm"]/2.)
    current_grip = grip.copy()
    if grasp_height:
        tool_ots = flange.compose(RigidTransform(tcp_m,ref["rotation_in_flange"]))
        tip = grip + grasp_height.tip_offset(tool_ots.rotation)
        tcp_height = height + table["side_mm"]/2.
        tip_height = tcp_height + float((tip-grip) @ normal)
        emit(f"OPTICAL PREVIEW | TCP {tcp_height:.2f} mm above table | open tip centre "
             f"{tip_height:+.2f} mm above table (estimate, no contact sensing)")
    if home is not None:
        tool = RigidTransform(tcp_m,ref["rotation_in_flange"])
        try:
            check_entry(grip,normal,None if grasp_height else targets,height,
                        open_tip_floor_mm=tcp_height-grasp_height.extension_mm if grasp_height else None)
            if tilt > 5.:
                raise ValueError("Home requires a nearly vertical empty tool (tilt <= 5 deg)")
            path = home_geometry(home,base.compose(flange).compose(tool),base.inverse(),normal,height)
        except ValueError as exc:
            emit(f"HOME BLOCKED | {exc}")
            return ready
        emit(f"HOME PREVIEW (optical) | vertical {path['rise_mm']:+.1f} mm, horizontal "
             f"{path['horizontal_mm']:.1f} mm, rotation {path['angle_deg']:.2f} deg | "
             f"home height {path['height_mm']:.1f} mm. Check the path visually.")
        if targets is None:
            if height < 68.:
                emit("INITIAL VERTICAL EXIT | after P/O. No lateral travel or rotation at low height.")
            return {"HOME"}
        # Preview the subsequent approach from the saved pose. The live
        # trajectory uses RDK feedback after the separate HOME confirmation.
        flange = base.inverse().compose(home).compose(tool.inverse())
        grip = vector_mm(flange.point(tcp_m))
    for target in targets:
        if clearance and nearest_spacing_mm(target,targets) < clearance.spacing_mm:
            if detail:
                emit(f"{target['id']} BLOCKED: need center spacing >= {clearance.spacing_mm:g} mm")
            continue
        c = vector_mm(target["center_ots_m"])
        xy,h = projected(grip-c,normal)
        horizontal = float(np.linalg.norm(xy))
        reach = max(math.hypot(*base.point(p/1000.))*1000 for p in (grip, c, c+h*normal))
        if jaw_axis is not None or tilt_only:
            try:
                plan = turn_plan(flange, base.inverse(), normal, jaw_axis, tcp_m,
                                 c/1000., tilt_only=tilt_only)
            except ValueError as exc:
                if detail:
                    emit(f"{target['id']} BLOCKED: {exc}")
            else:
                ready.add(target["id"])
                if plans is not None:
                    plans[target["id"]] = plan
                if detail:
                    emit(f"{target['id']} | rotate {plan['angle_deg']:.1f} deg | "
                         f"TCP height during turn {plan['sweep_min_height_mm']:.1f}.."
                         f"{plan['sweep_max_height_mm']:.1f} mm | transit {plan['transit_mm']:.1f} mm | "
                         f"then horizontal {plan['lateral_mm']:.1f} mm")
        elif tilt <= 5 and 65 <= h <= 125 and horizontal <= 410 and reach <= PICK_BASE_RADIUS_MM:
            ready.add(target["id"])
        if detail:
            emit(f"{target['id']} center OTS mm {c.round(1)} | ball above top {target['marker_height_mm']:.1f} mm | "
                 f"horizontal {horizontal:.1f} mm | grip radius at cube {math.hypot(*base.point(c/1000.))*1000:.1f} mm")
    mode = "auto-turn preview, edges along OTS X" if jaw_axis is not None else "manual staging (65..125 mm, <=5 deg)"
    if tilt_only:
        mode = "tilt only, jaw yaw NOT checked"
    emit(f"Configured TCP OTS mm {current_grip.round(1)} | above center {height:.1f} mm | "
         f"tilt {tilt:.1f} deg | {mode} | staging geometry {''.join(sorted(ready)) or 'BLOCKED'}")
    return ready


def run_home_stage(folder, *, allow_enable=False, stack9_home=None, station_return=False):
    """Move the unloaded tool to Home. The caller holds the station control lock."""
    if station_return:
        from tools.rizon_station_route import run_route, session_poses
        if stack9_home is not None and session_poses().stack9 and stack9_home != session_poses().home:
            raise ValueError("Stack9 Home differs from the surveyed station. Select --layout surveyed and check station calibration.")
        return run_route(folder, allow_enable=allow_enable, scope="stack" if stack9_home is not None else "home")
    from holosync.stack9_console import write_motion_message
    from tools.rizon_home_first import HomeFirstOperator
    from tools.rizon_inward import InwardTrial, station

    ref, home = station()
    for_stack9 = stack9_home is not None
    if for_stack9:
        # The guest owns an independent fixed target and reports it before START.
        home = stack9_home
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with console_keys(single_press=True) as key, MotionAudit(folder) as log, \
            MotionStateLog(folder / "states.jsonl") as stream:
        log.prepare("console.log","host-timing.jsonl")
        def emit(message):
            if for_stack9:
                return write_motion_message(log, message, name="console.log")
            print(message, flush=True)
            log.line("console.log",message)

        op = HomeFirstOperator(InwardTrial(ref, home), emit, stream,
                               home_only=True, allow_enable=allow_enable, for_stack9=for_stack9)
        if for_stack9:
            op.wrench_path = folder / "wrench.jsonl"
        label = "Stack9 overhead Home" if for_stack9 else "Home entry"
        emit(label + " | Verify unloaded tool and clear translation and rotation. Esc or Ctrl+C stops.")
        command = LAUNCH + ("stack9-home" if for_stack9 else "home-first") + (" --enable" if allow_enable else "")
        result = run_session([*ssh_command(guest_address()), command], op, lambda _: None, key, emit)
    result["mode"] = "home-only"
    result["home_profile"] = "stack9-overhead" if for_stack9 else "station"
    if for_stack9 and op.enable_requested:
        result["enable_recheck"] = op.enable_recheck
    result["target_tcp_base_m_xyzw"] = [*home.position, *home.rotation]
    result["home_stage_folder"] = str(folder.resolve())
    result["stack9_authorized"] = bool(for_stack9 and op.authorized and op.start_confirmed
                                       and op.trial.phase == "COMPLETE" and result["complete"]
                                       and result["status"] == "STOP_CONFIRMED"
                                       and result.get("home_joint_sample"))
    write_json(folder / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check",action="store_true",help="Read Motive only")
    modes.add_argument("--check-home",action="store_true",
                       help="Preview four-finger Home with EE only. No cube lock, VM or robot connection")
    modes.add_argument("--guide-home",action="store_true",
                       help="Continuously preview Home entry from EE only. No robot connection")
    modes.add_argument("--home-only",action="store_true",
                       help="Move the unloaded tool to the saved base-frame Home and stop; no gripper IO or pick")
    modes.add_argument("--guide",action="store_true",help="Motive-only staging monitor, Ctrl+C to end")
    modes.add_argument("--pick",choices=("A","B","C"),help="One local trial with live motion and IO")
    modes.add_argument("--cycle",action="store_true",
                       help="Live supervised A/B/C attempts. START authorizes automatic IO, motion and Home. Tilt only.")
    parser.add_argument("--speed",type=int,choices=(1,2),
                        help="Cycle travel multiplier (default 1). 2 doubles long open-tool translations only.")
    parser.add_argument("--smooth",action="store_true",
                        help="Continuous open-tool travel for --cycle, 100 Hz target during ramps. Implies --speed 2.")
    parser.add_argument("--home-first",action="store_true",
                        help="Compatibility flag. All automatic cycles start at station Home and return after each release")
    parser.add_argument("--enable",action="store_true",
                        help="Permit drive enable (brake release). --cycle and --home-only include it in START; manual --pick prompts for ENABLE")
    parser.add_argument("--marker-height-mm",type=float,help="Optional center height above top face")
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument("--jaws",metavar="FILE",help="Jaw calibration JSON or latest. Enable turn for edges along native OTS X")
    orientation.add_argument("--tilt-only",action="store_true",
                             help="Straighten flange +Z toward table without jaw calibration or yaw alignment")
    parser.add_argument("--table",type=Path,default=ROOT/"grasp_check_A.csv")
    parser.add_argument("--clearance-mm",nargs=3,type=float,metavar=("OPENING","TIP_TABLE","PALM_BALL"))
    args = parser.parse_args(argv)
    if args.home_only:
        if (args.cycle or args.speed is not None or args.home_first or args.smooth or args.jaws or
                args.tilt_only or args.clearance_mm or args.marker_height_mm is not None):
            parser.error("--home-only accepts only the optional --enable")
        directory = ROOT/"artifacts/rizon_sessions"
        directory.mkdir(parents=True,exist_ok=True)
        folder = directory/(timestamp()+"_home_only")
        folder.mkdir()
        print("Home-only log:",folder,flush=True)
        with station_edit(directory/"rizon_control_or_probe"):
            result = run_home_stage(folder, allow_enable=args.enable, station_return=True)
        return 0 if result["complete"] else 2
    if args.home_first and not (args.cycle and args.smooth):
        parser.error("--home-first requires --cycle --smooth")
    if args.speed is not None and not args.cycle:
        parser.error("--speed is for --cycle only")
    if args.smooth and (not args.cycle or args.speed == 1):
        parser.error("--smooth requires --cycle and implies --speed 2")
    args.speed = args.speed or (2 if args.smooth else 1)
    if args.cycle:
        if args.jaws is not None or args.clearance_mm:
            parser.error("--cycle requires the configured four-finger station, tilt-only")
        args.pick,args.tilt_only = "A",True
    if args.enable and not args.pick:
        parser.error("--enable requires --pick or --cycle")
    if not args.pick and args.clearance_mm:
        parser.error("--clearance-mm is for --pick only")
    clearance = None
    ref,fit = load_chain()
    jaw_path = jaw_axis = None
    if args.jaws is not None:
        if args.jaws == "latest":
            files = sorted((ROOT/"configs/station.local.registrations").glob("rizon-jaws-*.json"))
            if not files:
                raise ValueError("No jaw direction calibration. Run tools/teach_rizon_jaws.py first.")
            jaw_path = files[-1]
        else:
            jaw_path = Path(args.jaws).resolve()
        jaw_axis = load_jaws(jaw_path,ref)
        print("Jaw reference:",jaw_path,"| assumes all cube edges parallel to OTS X")
    table = read_target(args.table,ref["cube_side_mm"],top_sample=5)
    geometry = read_json(DEFAULT_STATION)["robot"].get("gripper_geometry")
    if args.cycle and geometry is None:
        parser.error("--cycle requires the four-finger station")
    if (args.check_home or args.guide_home) and geometry is None:
        parser.error("Home preview requires the four-finger station")
    grasp_height = None
    if geometry is not None:
        if args.clearance_mm is not None:
            parser.error("--clearance-mm is for legacy two-finger stations only; use station gripper_geometry")
        clearance = FourFingerOpening.from_station(geometry,ref)
        grasp_height = load_grasp_height(ref,table,geometry)
        if args.cycle and grasp_height.raise_mm < 5.:
            parser.error("--cycle requires the raised four-finger grasp profile (at least 5 mm)")
    elif args.pick:
        values = args.clearance_mm
        if values is None:
            values = list(map(float,input("Measured mm: open width, fingertip/table gap, palm/ball gap at grasp depth (space-separated): ").split()))
        if len(values)!=3:
            parser.error("Expected three measured values in mm")
        clearance = Clearance(*values)
        clearance.check(table["side_mm"])
    folder = HAND_EYE.parent/"three_pick"/timestamp()
    folder.mkdir(parents=True)
    print("Folder:",folder)
    guard = station_edit(ROOT/"artifacts/rizon_sessions/rizon_control_or_probe") if args.pick else nullcontext()
    with guard, (folder/"console.log").open("x",encoding="utf8") as log:
        def emit(s):
            print(s,flush=True)
            print(s,file=log,flush=True)
        emit(f"Hand-eye={fit['quality_status']} | fixed START translation correction | no activation of saved transforms")
        emit(f"Control point = configured TCP | {ref['elements_tool']} | "
             f"flange XYZ mm {vector_mm(tcp_offset(ref)).round(3)} | preview only until START verification")
        if isinstance(clearance,FourFingerOpening):
            low,high = grasp_height.tip_window_mm
            emit(f"Four fingers | opening X/Y {clearance.opening_x_mm:g}/{clearance.opening_y_mm:g} mm | "
                 f"center spacing >= {clearance.spacing_mm:g} mm | tip/table and palm/ball NOT measured; inspect visually")
            emit(f"Open tip centre = TCP local +Z {grasp_height.extension_mm:g} mm | "
                 f"TCP descent target {grasp_height.descent_target_mm:.3f} mm above table | "
                 f"G at estimated tip height {low:g}..{high:g} mm. "
                 "No contact sensing. Stop on pressure, deflection or uncertainty.")
        with RizonBallNatNet(name=ref["marker_name"],rigid_body_id=ref["rigid_body_id"],multicast=True) as source:
            plans = {}
            home = load_home(ref) if isinstance(clearance,FourFingerOpening) and not args.guide else None
            deferred = home is not None and bool(args.pick)
            if args.cycle or args.check_home or args.guide_home:
                from tools.rizon_station_route import poses
                station = poses()
                emit(f"STATION HOME | TCP base mm {vector_mm(station.home.position).round(3)} | "
                     f"low working reference {vector_mm(home.position).round(3)}")
            elif home is not None:
                emit(f"Working reference | fixed base TCP mm {vector_mm(home.position).round(3)} | "
                     "START, P, O, verify open and empty, then HOME + Enter. No IO during Home.")
            if args.check_home or args.guide_home:
                emit("Diagnostic OTS only. No VM or robot connection. RDK rechecks the start independently.")
                if args.check_home:
                    row = wait_for_ee(source,ref,emit,preview=True)
                    report = station_preview(row,ref,fit,station,emit)
                    if report:
                        write_json(folder/"home_preflight.json",report)
                    return 0 if report and report["origin"] else 2
                try:
                    while True:
                        station_preview(source.latest(),ref,fit,station,emit)
                        time.sleep(.5)
                except KeyboardInterrupt:
                    return 0
            if args.cycle:
                targets=current=None
                emit("A/B/C | Start only at station Home or a checked work reference. "
                     "Motive lock at the low reference on every attempt.")
            elif deferred:
                targets = None
                emit("Before P/O verify load support and opening clearance. "
                     "Low start uses vertical withdrawal before horizontal motion.")
                current = wait_for_ee(source,ref,emit)
            else:
                targets = lock_targets(source,ref,table,emit,marker_height_mm=args.marker_height_mm)
                current = source.latest()
            if not args.cycle and not current:
                raise ValueError("Lost Motive EE after target lock; repeat the check")
            evidence = None if args.cycle else model_report(ref, current)
            if evidence and evidence["method"] == "local_geometry":
                emit(f"EE GEOMETRY OK | {evidence['marker_count']} markers | "
                     f"max {evidence['max_mm']:.6f} mm, RMS {evidence['rms_mm']:.6f} mm, "
                     f"origin {evidence['origin_mm']:.6f} mm | limit {evidence['limit_mm']} mm")
            elif evidence:
                emit("EE legacy reference without geometry: exact model hash matched")
            ready=set() if args.cycle else staging(current,ref,fit,table,targets,emit,jaw_axis=jaw_axis,plans=plans,
                          tilt_only=args.tilt_only,clearance=clearance,home=home,grasp_height=grasp_height)
            archive = dict(targets=targets,table=table,ref=ref,selected="ABC" if args.cycle else args.pick,
                       cycle=args.cycle,travel_speed_multiplier=args.speed,smooth=args.smooth,
                       grasp_height_above_table_mm=dict(vars(grasp_height),target_mm=grasp_height.target_mm,
                           descent_target_mm=grasp_height.descent_target_mm,
                           window_mm=grasp_height.window_mm,tip_window_mm=grasp_height.tip_window_mm) if grasp_height else None,
                       target_policy="lock_after_home" if deferred else "locked_at_start_rdk_only_ots_diagnostic",
                       first_home_vertical_exit=deferred and not args.cycle,
                       current_tcp_home_first=args.cycle,
                       home_tcp_base_m_xyzw=vars(home) if home else None,
                       grasp_center_source="open_tip_center" if grasp_height else "configured_tcp",
                       control_point_source="configured_tcp",
                       open_tip_in_tcp_mm=[0.,0.,grasp_height.extension_mm] if grasp_height else None,
                       flange_from_marker=fit["flange_from_marker"],
                       ee_model_check=evidence,
                       handeye_status=fit["quality_status"],ots_from_robot=fit["ots_from_robot"],
                       clearance_mm=vars(clearance) if clearance else None, gripper_geometry=geometry,
                       vertical_gaps_checked=isinstance(clearance,Clearance), allow_enable=args.enable,
                       jaw_reference=str(jaw_path) if jaw_path else None, tilt_only=args.tilt_only, turn_plans=plans)
            if args.cycle:
                archive.update(home_tcp_base_m_xyzw=vars(station.home),
                               work_transition_tcp_base_m_xyzw=vars(station.work),
                               work_reference_tcp_base_m_xyzw=vars(home),
                               target_policy="lock_each_leg_at_work_reference")
            write_json(folder/("home_preflight.json" if deferred else "targets.json"),archive)
            if args.guide:
                emit("Passive OTS monitor only. Ctrl+C ends this monitor, not a separate FreeDrive session.")
                try:
                    while True:
                        time.sleep(.4)
                        staging(source.latest(),ref,fit,table,targets,emit,detail=False,jaw_axis=jaw_axis,
                                tilt_only=args.tilt_only,clearance=clearance,grasp_height=grasp_height)
                except KeyboardInterrupt:
                    return 0
            if args.check:
                emit("Check only. No VM or robot connection.")
                return 0
            if deferred and not args.cycle and "HOME" not in ready:
                raise ValueError("Home entry blocked. No VM or robot connection.")
            if not deferred and args.pick not in ready:
                raise ValueError("Staging geometry failed. Use --guide. No robot connection.")
            turn = (Orientation(plans[args.pick],RigidTransform(**fit["ots_from_robot"]))
                    if not deferred and (jaw_path or args.tilt_only) else None)
            trial_args=dict(ref=ref, fit=fit, table=table, targets=targets, letter=args.pick,
                        clearance=clearance, turn=turn,home=home,grasp_height=grasp_height,
                        marker_height_mm=args.marker_height_mm,jaw_axis=jaw_axis,tilt_only=args.tilt_only,
                        cycle=args.cycle,smooth=args.smooth)
            emit("LIVE. Check empty tool, clear workspace and local stop.")
            emit("TCP arrival | Check each segment endpoint within 2 mm for four quiet samples. "
                 "An unmet endpoint times out before the next action.")
            if args.cycle:
                emit("STATION HOME and work transitions | " + STACK9_SPEED_NOTICE)
                if args.smooth:
                    emit("LOCAL PICK SMOOTH | 100 Hz target during interpolation. Continuous open-tool travel up to "
                         "10 mm/s, near-table vertical travel up to 5 mm/s. Loaded speed and stop limits unchanged.")
                else:
                    emit(f"LOCAL PICK TRAVEL {args.speed}x | open-tool segments >=8 mm peak {5*args.speed} mm/s. "
                         "Short steps, loaded moves, rotation and stop limits unchanged.")
                emit("AUTO A/B/C | START runs the entire cycle. No manual keys after START. "
                     "Power may actuate jaws. No open/closed sensor or grip confirmation.")
                emit("Confirm empty unloaded tool, no contact, clear translation and turn sweeps, isolated workcell and local stop. "
                     "No automatic obstacle avoidance. Stay outside and supervise the entire cycle.")
                emit("One 6 mm lift attempt each, return vertically and open. OTS required at travel height. "
                     "Occlusion near the table is diagnostic only. Stop if the tool or cube catches.")
                from tools.rizon_three_cycle import run_station_cycle
                result = run_station_cycle(folder, args, source, emit, archive, trial_args)
                return 0 if result["complete"] else 2
            elif deferred:
                emit("P powers DO1 and may actuate the valve. O opens DO8. HOME goes to the local work reference. "
                     "Confirm open and empty before HOME. Wait for fresh A/B/C. F stops locally before station Home.")
            trial = Trial(**trial_args)
            emit("Keep cubes stationary. After target lock, RDK feedback only. OTS loss or movement will NOT stop motion.")
            emit("Verify position visually before each step. Stop manually if anything moves or clearance is uncertain.")
            if args.tilt_only:
                emit("No jaw yaw alignment. Before D verify all fingers clear the cube, before G verify contact geometry.")
            if args.enable:
                emit("If prompted, ENABLE + Enter requests drive enable and may release brakes. STOP does not disable drives.")
            emit("Esc / Ctrl+C or Enter outside a valid confirmation stops. No release or return on abort.")
            with (folder/"states.jsonl").open("x",encoding="utf8",buffering=1) as stream, \
                    (folder/"startup_poses.jsonl").open("x",encoding="utf8") as trace, console_keys(single_press=True) as key:
                op=Operator(trial,emit,lambda row:stream.write(json.dumps(row,allow_nan=False)+"\n"),
                            allow_enable=args.enable,speed=args.speed,
                            record_trace=lambda row:trace.write(json.dumps(row,allow_nan=False)+"\n"))
                launch = LAUNCH + "live" + (" --enable" if args.enable else "")
                result=run_session([*ssh_command(guest_address()),launch],op,
                                   lambda _:source.latest(blocking=op.pre_start is None),key,emit)
                if deferred:
                    result["post_home_lock"] = trial.lock_evidence
                    if trial.lock_evidence:
                        if trial.turn:
                            plans[args.pick] = trial.turn.plan
                        write_json(folder/"targets.json",dict(archive,targets=trial.targets,
                                                              post_home_lock=trial.lock_evidence))
            if deferred:
                write_json(folder/"local-stop.json",result)
                result=finish_manual_pick(result,folder,emit)
            write_json(folder/"result.json",result)
            return 0 if result["complete"] else 2


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,EOFError,RuntimeError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired) as e:
        sys.exit(f"Three-pick: {e}")
