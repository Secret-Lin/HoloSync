"""Optional station-side adapter. No network or input source in the console launcher."""
from contextvars import ContextVar
from contextlib import contextmanager

current_operator = ContextVar("stack9_operator", default=None)


def preview_sink():
    """Resolve on the station thread before dispatch to any worker."""
    op = current_operator.get()
    return op.twin_preview if getattr(op, "twin", None) is not None else None


def display_preflight(report):
    """Expose the screened source of a stationary camera check, never a motion request."""
    op = current_operator.get()
    if op is None or getattr(op, "mode", None) != "CHECK":
        return
    if preview_sink() is not None:
        op.twin.preflight = (report.get("digital_twin") or {}).get("twin_preview")
    if getattr(op, "display_poses", None) is None:
        return
    op.check_target = None
    moves = report.get("plan",{}).get("moves")
    if (report.get("preflight_passed") and report.get("camera_stable") and moves
            and report.get("digital_twin",{}).get("blocked") is False):
        move = moves[0]
        op.check_target = {k:move[k] for k in ("site","color","layer","source_center_ots_m")}


def display_transfer(path=None, move=None):
    """Only the committed Home task can supply a robot target to a headset."""
    operator = current_operator.get()
    if operator is not None:
        if getattr(operator, "twin", None) is not None:
            operator.twin.running = None
        operator.display_step = (path, dict(move), None) if path is not None else None


def display_action(path, action):
    """Publish a single reference on the station thread, without I/O or UI locks."""
    operator = current_operator.get()
    if operator is not None:
        step = getattr(operator, "display_step", None)
        if step is not None and step[0] is path:
            operator.display_step = (path, step[1], action)


@contextmanager
def operator_session(adapter):
    token = current_operator.set(adapter)
    try:
        yield
    finally:
        current_operator.reset(token)
