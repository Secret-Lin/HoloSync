"""Stack9 display policy. The complete session transcript stays on disk."""
from contextlib import contextmanager, redirect_stdout
import json
import re
import sys
import threading
from holosync.stack9_state_log import MotionAudit


class _FusionOutput:
    """The external manager prints JSON. Route only its routine camera events."""

    def __init__(self, terminal, stream):
        self.terminal = terminal
        self.stream = stream
        self.owner = threading.get_ident()
        self.pending_newline = False

    def __getattr__(self, name):
        return getattr(self.terminal, name)

    def write(self, text):
        if threading.get_ident() != self.owner:
            return self.terminal.write(text)
        if self.pending_newline:
            self.pending_newline = False
            if text == "\n":
                return len(text)
        if text.startswith("{") and '"FusionManager"' in text:
            try:
                row = json.loads(text)
            except ValueError:
                return self.terminal.write(text)
            if isinstance(row, dict) and row.get("component") == "FusionManager":
                print(text.rstrip("\n"), file=self.stream, flush=True)
                if row.get("event") in {"new_fusion_instance", "perf", "perf_final",
                                        "stale_observation_rejected", "innovation_rejected",
                                        "sensor_observation_isolated"}:
                    self.pending_newline = not text.endswith("\n")
                    return len(text)
        return self.terminal.write(text)


@contextmanager
def route_fusion_output(stream):
    if stream is None:
        yield
    else:
        with redirect_stdout(_FusionOutput(sys.stdout, stream)):
            yield


_NETWORK_DETAIL = re.compile(
    r"^(?:[0-9.]+ (?:dev |lladdr )|PING |64 bytes from |--- .* ping statistics ---|"
    r"\d+ packets transmitted, \d+ received, 0% packet loss|rtt min/avg/max/)"
)
_ROUTINE = ("PK RATE ", "PK ENABLE_STABLE ", "PK BRAKE_RELEASE ", "PK REFERENCE ", "PK MODE_MS ",
            "PK DONE ", "PK FEATURE ", "PK READY ",
            "REQUEST ", "TCP VERIFIED |", "Home handoff | required Home TCP ", "CURRENT TCP BASE mm ",
            "ONE START FOR STACKING |", "Camera check before_vm matched after ")
_ACTION = re.compile(r"^(red|green|blue) -> S[1-4] layer [123] \| (\w+)$")
_RDK_INFO = re.compile(r"^\[\d{4}-\d\d-\d\d .+?\] \[info\] (?:=|Serial number:|Degrees of freedom:|"
                       r"Software version:|\[flexiv::Robot\] (?:Network service |Connection established|"
                       r"Server information:|Initialization complete))")


def motion_console_line(message):
    """Hide known diagnostics only. Unknown messages and alarms stay visible."""
    text = message.strip()
    if not text:
        return None
    if re.search(r"\b(error|warning|fault|failed|abort|unsafe|alarm|stop|emergency)\b", text, re.I):
        return message
    if text.startswith(_ROUTINE) or _NETWORK_DETAIL.match(text):
        return None
    # The normal sweep adds three waits per transfer. Keep actual camera
    # availability problems, timeouts and every TWIN HOLD on screen.
    if (re.fullmatch(r"Waiting for fresh local evidence before \w+: Digital Twin checking planned sweep", text)
            or re.fullmatch(r"Digital Twin \(Home scene\) \| \w+ \| checking path from measured joints", text)
            or re.fullmatch(r"(?:Camera check|Digital Twin \(Home scene\)) \w+ matched after \d+\.\d+ s\.", text)):
        return None
    if _RDK_INFO.match(text) or re.fullmatch(r"Transfer \d+: (red|green|blue) -> S[1-4] layer [123]", text):
        return None
    action = _ACTION.fullmatch(text)
    if action and action[2] in {"power", "open_empty", "raise_at_home", "above_source", "down_to_source",
                                 "lift_loaded", "carry", "lower_to_support", "withdraw", "return_overhead"}:
        return None
    return message


def write_motion_message(log, message, *, name="motion-console.log"):
    if isinstance(log, MotionAudit):
        log.line(name, message)
    else:
        print(message, file=log, flush=True)
    line = motion_console_line(message)
    if line:
        print(line, flush=True)
