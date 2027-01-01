"""Three local Motive trials, each bracketed by checked, empty-tool station journeys.

Only the initial station route can request drive enable and operator START.
The caller owns the station lock for all sessions. No saved receipt is read
back as authority to start another session.
"""
import json
from pathlib import Path

from holosync.rizon_three_pick import Trial
from holosync.spatial import RigidTransform
from holosync.station_init import write_json
from tools.rizon_home_first import HomeFirstOperator, near
from tools.rizon_inward import InwardTrial
from tools.rizon_session import console_keys
from tools.rizon_station_route import poses, run_route, verified_route
from tools.rizon_three_pick import LAUNCH, Operator, run_session, staging, wait_for_ee
from tools.rizon_vm import guest_address, ssh_command


class _LowEntry(HomeFirstOperator):
    """Only descend from the just-verified fixed work transition to its low reference."""

    def __init__(self, trial, work, emit, record, **kwargs):
        super().__init__(trial, emit, record, **kwargs)
        self.work = work
        self.authorized = True

    def _check_work(self, tcp):
        if not near(tcp, self.work, .002, .35):
            raise ValueError("ABC entry lost the verified work transition")

    def state(self, line, row, now, char=""):
        if self.entry == "CONFIRM":
            data = list(map(float, line.split()[4:]))
            tcp = RigidTransform(data[:3], data[3:]).compose(self.trial.tool)
            self._check_work(tcp)
            if self.preview is None:
                self.preview = tcp
        return super().state(line, row, now, char)

    def lock_reference(self, line):
        super().lock_reference(line)
        data = self.reference["tcp_m_xyzw"]
        self._check_work(RigidTransform(data[:3], data[3:]))


def _clean(result):
    return (result.get("complete") is True and result.get("status") == "STOP_CONFIRMED"
            and result.get("start_confirmed") is True and result.get("phase") == "COMPLETE"
            and result.get("stop_reason") == "Trial complete" and result.get("exit_code") == 0
            and not result.get("controller_status_before_stop") and not result.get("following_fault"))


def _local_session(folder, trial, source, p, emit, speed, *, low_only=False):
    """Retain the negotiated smooth or stepped guest profile for the actual pick."""
    folder.mkdir()
    emit(f"{trial.letter} | Local {'entry only' if low_only else 'pick only'}. "
         "HOME in this session means the low working reference. STATION HOME follows a verified release and stop.")
    entry = low_only or trial.smooth
    with (folder/"states.jsonl").open("x", encoding="utf8", buffering=1) as states, \
            (folder/"startup_poses.jsonl").open("x", encoding="utf8") as traces, \
            console_keys(single_press=True) as key:
        def record(row):
            print(json.dumps(row, allow_nan=False), file=states)

        def trace(row):
            print(json.dumps(row, allow_nan=False), file=traces)

        if low_only:
            op = _LowEntry(InwardTrial(trial.ref, p.low), p.work, emit, record,
                           home_only=True, record_trace=trace)
        elif entry:
            op = _LowEntry(trial, p.work, emit, record, speed=speed, record_trace=trace)
        else:
            op = Operator(trial, emit, record, speed=speed, record_trace=trace)
            op.cycle_work_start = True
        command = LAUNCH + ("home-first" if entry else "live")
        observe = (lambda _: None) if low_only else (
            lambda _: source.latest(blocking=not entry and op.pre_start is None))
        result = run_session([*ssh_command(guest_address()), command], op, observe, key, emit)
        if entry:
            result["post_home_ee"] = op.optical_evidence
        result["locks"] = op.locks
        write_json(folder/"result.json", result)
        return result


def run_station_cycle(folder, args, source, emit, archive, trial_args):
    """A fixed A, B, C sequence. Any interruption terminates the whole batch."""
    folder = Path(folder)
    p = poses()
    if trial_args["home"] != p.low:
        raise ValueError("Station and ABC working references differ")
    first = Trial(**trial_args, station_leg=True)
    attempts, locks, steps, returns = [], [], [], []
    report = dict(complete=False, cycle=True, status="NOT_STARTED", attempts=attempts,
                  locks=locks, stages=steps, station_returns=returns, travel_speed_multiplier=args.speed,
                  smooth=args.smooth, station_home=vars(p.home), work_reference=vars(p.low))

    def stage(name, result, valid):
        steps.append(dict(name=name, valid=bool(valid), status=result.get("status"),
                          stop_reason=result.get("stop_reason")))
        report.update(status=result.get("status"), last_stage=name)
        if not valid:
            reason = result.get("stop_reason")
            report["stop_reason"] = reason if reason and reason != "Trial complete" else "Missing verified stop"
            emit(f"ABC STOP | {name} | check {folder/name}. No further motion or IO.")
        return bool(valid)

    def route(name, *, initial=False, to_work=False):
        result = run_route(folder/name, to_work=to_work, allow_enable=initial and args.enable,
                           authorized=not initial, scope="cycle")
        valid = (_clean(result) and verified_route(result, folder/name, p, to_work)
                 and (initial or to_work or result.get("origin") == "low"))
        if initial:
            report["start_confirmed"] = valid
        return stage(name, result, valid)

    emit("ABC | One START covers station Home, work entry, three local attempts and all returns. "
         "Each local session writes power and open. Check the unloaded tool and both transfer paths.")
    previous = None
    try:
        if not route("initial_home", initial=True):
            return report
        for letter in "ABC":
            trial = first if previous is None else Trial(**trial_args, station_leg=True)
            if previous is not None:
                trial.continue_after(previous)
            if trial.letter != letter:
                raise ValueError("Unexpected ABC station sequence")
            emit(f"{letter} | Station Home to work transition, then low working reference")
            if not route(letter+"_work", to_work=True):
                return report
            if not trial.smooth:
                # HOME_FIRST_V2 requires SMOOTH. Stop before IO and use a new
                # original-speed CYCLE/CYCLE2 session for a stepped local trial.
                name = letter+"_low"
                low = _local_session(folder/name, trial, source, p, emit, args.speed, low_only=True)
                if not stage(name, low, _clean(low)):
                    return report
                current = wait_for_ee(source, trial.ref, emit)
                ready = staging(current, trial.ref, trial_args["fit"], trial_args["table"], None, emit,
                                tilt_only=True, clearance=trial.clearance, home=p.low,
                                grasp_height=trial.grasp_height)
                if "HOME" not in ready:
                    raise ValueError("Working reference not confirmed by Motive")
            name = letter+"_pick"
            local = _local_session(folder/name, trial, source, p, emit, args.speed)
            locks.extend(local["locks"])
            if not stage(name, local, _clean(local) and trial.released_at_work()):
                return report
            attempts.extend(trial.cycle_results)
            emit(f"{letter} | OPEN acknowledged and table checked. Returning to station Home.")
            if not route(letter+"_home"):
                return report
            returns.append(letter)
            emit(f"{letter} | STATION HOME verified, stopped.")
            previous = trial
        report["complete"] = (returns == list("ABC") == [a["letter"] for a in attempts]
                              == [lock["letter"] for lock in locks])
        if report["complete"]:
            emit("A/B/C | 3 attempts, 3 verified station returns. No physical grip confirmation.")
        return report
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="INTERRUPTED", stop_reason=str(exc) or type(exc).__name__)
        raise
    finally:
        # Logging is the only finalizer. Never dispatch a retreat on an exception.
        write_json(folder/"targets.json", dict(archive, locks=locks))
        write_json(folder/"result.json", report)
