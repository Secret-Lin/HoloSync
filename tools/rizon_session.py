"""Windows console supervisor for a single, non-restarting FreeDrive session."""
from contextlib import contextmanager
import queue
import re
import signal
import subprocess
import sys
import threading
import time


@contextmanager
def console_keys(*, single_press=False):
    import ctypes
    from ctypes import wintypes
    import msvcrt
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Use an interactive Windows console, without redirection.")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
    mode = wintypes.DWORD()
    if not api.GetConsoleMode(handle, ctypes.byref(mode)):
        raise ctypes.WinError(ctypes.get_last_error())
    # Read Ctrl+C as a key so that PowerShell cannot terminate the SSH child
    # before the guest has reported whether the controller actually stopped.
    if not api.SetConsoleMode(handle, (mode.value | 0x80) & ~(1 | 0x40)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        class Record(ctypes.Structure):
            # INPUT_RECORD header, then the 16-byte KEY_EVENT_RECORD union.
            _fields_ = [("kind", wintypes.WORD), ("down", wintypes.BOOL),
                        ("repeat", wintypes.WORD), ("vk", wintypes.WORD),
                        ("scan", wintypes.WORD), ("char", wintypes.WCHAR),
                        ("control", wintypes.DWORD)]
        held = set()
        def key():
            count = wintypes.DWORD()
            event = Record()
            while True:
                if not api.GetNumberOfConsoleInputEvents(handle, ctypes.byref(count)):
                    raise ctypes.WinError(ctypes.get_last_error())
                if not count.value:
                    return ""
                if not api.ReadConsoleInputW(handle, ctypes.byref(event), 1, ctypes.byref(count)):
                    raise ctypes.WinError(ctypes.get_last_error())
                if event.kind == 1:
                    if not event.down:
                        held.discard(event.vk)
                        continue
                    if event.vk == 0x43 and event.control & 0xC:
                        return "\x03"
                    if single_press or event.vk in (0x41, 0x43, 0x47, 0x50, 0x20, 0x55):
                        if event.vk in held or event.control & 0xf:
                            continue
                        held.add(event.vk)
                    if event.char != "\0":
                        return event.char
        yield key
    finally:
        api.SetConsoleMode(handle, mode.value)


class GripperKeys:
    """One explicit absolute level per press. Never infer the actual DO state."""

    SWITCHES = {"c": 9, "g": 8}

    def __init__(self, emit, first_high, first_do8_high=True):
        self.emit = emit
        self.next_high = {9: first_high, 8: first_do8_high}
        self.pending = self.sent = None
        self.blocked = self.power_ack = False

    def hint(self):
        power = "DO1 write acknowledged." if self.power_ack else "Press P first -> DO1 HIGH. C/G locked."
        levels = " ".join(f"{k.upper()} -> DO{port} {'HIGH' if self.next_high[port] else 'LOW'} next."
                          for k, port in self.SWITCHES.items())
        self.emit(f"{power} {levels} No readback or automatic reset.")

    def press(self, char, now):
        key = char.lower()
        if self.blocked or self.pending or self.sent:
            self.emit("IO busy or unconfirmed. Key ignored.")
        elif key == "p":
            if self.power_ack:
                self.emit("DO1 HIGH was already requested in this session.")
            else:
                self.pending = (now, 1, 1)
        elif key in self.SWITCHES:
            if not self.power_ack:
                self.emit("Key ignored. Press P first and wait for DO1 HIGH acknowledgement.")
                return
            port = self.SWITCHES[key]
            self.pending = (now, port, int(self.next_high[port]))

    def fail(self):
        self.sent = self.pending = None
        self.blocked = True
        self.emit("IO not confirmed. Check locally. Further IO disabled. Enter/Ctrl+C still exits.")

    def heartbeat(self, seq, now):
        if self.sent:  # Guest always sends ACK before the next PING.
            self.fail()
        if self.pending:
            when, port, level = self.pending
            self.pending = None
            if 0 <= now - when <= .25:
                self.sent = (seq, port, level)
                command = "AUX1" if port == 1 else f"DO{port}"
                return f"{command} {seq} {level}"
            self.emit("IO key expired. No command sent.")
        return "PONG " + seq

    def receive(self, line):
        if not self.sent or line != "FD IO_ACK %s %d %d" % self.sent:
            self.fail()
            return
        _, port, level = self.sent
        self.sent = None
        if port == 1:
            self.power_ack = True
        else:
            self.next_high[port] = not level
        self.emit(f"RDK write returned for DO{port}={level}. Verify physical response locally.")
        self.hint()


def supervise(ssh, emit, key, enable=False, fixture=False, capture=None, *,
              gripper=False, io_only=False, first_high=True, first_do8_high=True):
    if io_only and enable or capture is not None and (gripper or io_only):
        raise ValueError("Incompatible IO, calibration or enable options")
    io = GripperKeys(emit, first_high, first_do8_high) if gripper or io_only else None
    stop = False
    def interrupt(*_):
        nonlocal stop
        stop = True

    old = signal.signal(signal.SIGINT, interrupt)
    proc = None
    started = confirmed = cancelled = ready = False
    send_start = False
    typed = ""
    stop_time = None
    inbox = queue.Queue()
    command = "bash /home/operator/holosync_ws/freedrive/launch.sh "
    if capture is not None:
        command += "calibrate-fixture" if fixture else ("calibrate --enable" if enable else "calibrate")
    elif io_only:
        command += "io-fixture" if fixture else "io-live"
    elif gripper:
        command += "grip-fixture" if fixture else ("grip-live --enable" if enable else "grip-live")
    else:
        command += "fixture" if fixture else ("live --enable" if enable else "live")
    last_reply = None
    active = False
    capture_error = None
    # Telemetry timestamps may use high-resolution QPC. Keep supervisory
    # deadlines and the existing hand-eye protocol on their original clock.
    telemetry_clock = getattr(capture, "telemetry_clock", time.monotonic)
    try:
        proc = subprocess.Popen([*ssh, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, bufsize=0,
                                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        def read_output():
            try:
                for raw in proc.stdout:
                    inbox.put((telemetry_clock(), raw.decode("utf-8", "replace").rstrip("\r\n")))
            finally:
                inbox.put(None)
        threading.Thread(target=read_output, daemon=True).start()

        def reply(line):
            proc.stdin.write((line + "\n").encode("ascii"))
            proc.stdin.flush()

        deadline = time.monotonic() + 25
        while True:
            char = key()
            if char in ("\x03", "\x1b"):
                stop = True
            elif char in ("\r", "\n"):
                if ready and typed == "START" and not started and not send_start:
                    send_start = True
                    typed = ""
                else:
                    stop = True
            elif char == "\b":
                typed = typed[:-1]
            elif char and ready and not started:
                typed = (typed + char)[:8]
                emit("Confirmation: " + typed)
            elif active and not stop and io and (char.lower() in io.SWITCHES or char.lower() == "p"):
                io.press(char, time.monotonic())
            now = time.monotonic()
            if now > deadline:
                stop = True
            if stop and stop_time is None:
                stop_time = now
                try:
                    reply("STOP")
                except OSError:
                    pass
                emit("IO exit requested." if io_only else "STOP requested. Waiting for the guest response.")
            if stop_time is not None and now - stop_time > 10:
                emit("Guest response timeout.")
                break
            try:
                item = inbox.get(timeout=0.015)
            except queue.Empty:
                continue
            if item is None:
                break
            received, line = item
            ping = re.fullmatch(r"FD PING ([0-9]+)", line)
            if ping:
                if not ready:
                    raise RuntimeError("Unexpected heartbeat before READY")
                deadline = time.monotonic() + 6
                if not stop:
                    last_reply = telemetry_clock()
                    if send_start and not started:
                        if capture is not None:
                            try:
                                if not capture.tracked():
                                    raise ValueError("OTS tracking invalid at START")
                            except Exception as exc:
                                capture_error = str(exc)
                                emit(f"{exc}; cancelling before actuation.")
                                stop = True
                                continue
                        started = True
                        reply("START " + ping[1])
                    elif io and active:
                        # A stop key may already be waiting while inbox.get() slept.
                        # Never queue a burst, and never starve the heartbeat.
                        if io.pending:
                            for _ in range(32):
                                extra = key()
                                if not extra:
                                    break
                                if extra in ("\r", "\n", "\x03", "\x1b"):
                                    stop = True
                                    break
                            else:
                                io.pending = None
                                emit("IO discarded: excessive keyboard input.")
                        if stop:
                            io.pending = None
                            continue
                        reply(io.heartbeat(ping[1], time.monotonic()))
                    else:
                        reply("PONG " + ping[1])
                continue
            if capture is not None and line.startswith(("FD FLANGE ", "FD INVALID_FLANGE")):
                if active and not stop:
                    try:
                        stop = capture.consume(line, received, last_reply) or stop
                    except Exception as exc:
                        capture_error = str(exc)
                        stop = True
                        emit(f"Calibration error; requesting STOP: {exc}")
                continue
            emit(line)
            if line == "FD READY":
                ready = True
                if enable and not fixture:
                    emit("ENABLE authorized: START may release the brakes.")
                if not io_only:
                    emit("Verify payload, Motion Bar, clear workspace and original PLAN-FreeDriveAuto.")
                if io:
                    emit("Clear the gripper and secure any load. DO1 may actuate the gripper.")
                    io.hint()
                emit("Type START then Enter within 60s. Empty Enter or Ctrl+C cancels.")
            elif line == "FD ACTIVE":
                active = True
                if not stop and hasattr(capture, "start_capture"):
                    try:
                        capture.start_capture()
                    except Exception as exc:
                        capture_error = str(exc)
                        stop = True
                        emit(f"Capture initialization failed. Requesting STOP: {exc}")
                emit("Press Enter or Ctrl+C to stop. Session limit: 120 seconds.")
            elif io and line.startswith(("FD IO_ACK ", "FD IO_REJECTED ", "FD IO_UNCONFIRMED ")):
                io.receive(line)
            elif line == ("FD IO_EXIT" if io_only else "FD STOP_CONFIRMED"):
                confirmed = True
            elif line == "FD NOT_STARTED":
                cancelled = True
        try:
            code = proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            code = 3
        if io and (io.sent or io.blocked):
            return 3
        if capture_error or (capture is not None and started and not confirmed):
            return 3
        if confirmed or cancelled:
            return code
        return code or 3
    finally:
        try:
            if proc is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()  # local SSH client only, never a substitute for a robot stop
                        proc.wait()
                proc.stdout.close()
            if io and io.sent:
                io.fail()
            if io_only and started and not confirmed:
                emit("IO exit unconfirmed. Check locally before continuing.")
            elif started and not (confirmed or cancelled):
                emit("STOP UNCONFIRMED. Check robot locally NOW. Do not restart.")
        finally:
            signal.signal(signal.SIGINT, old)
