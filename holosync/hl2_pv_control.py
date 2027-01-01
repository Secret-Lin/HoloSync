"""PV startup for both hl2ss control protocols used by the HL2 Unity plugin."""
import time


def start_pv_for_unity(lnm, sdk, host, sockopt):
    # START is destructive even on a ready subsystem: Channel_PV::Run()
    # closes the current MediaCapture before reopening it. RC is enabled in
    # HoloSyncHL2 and uses a different port from the single-reader PV stream.
    rc_port = sdk.IPCPort.REMOTE_CONFIGURATION
    try:
        with lnm.ipc_rc(host, rc_port, sockopt=sockopt) as rc:
            already_ready = rc.pv_get_subsystem_status()
    except Exception as error:
        raise RuntimeError(f"Cannot query PV state at {host}:{rc_port}: {error}. "
                           "No PV START sent; release any other Remote Configuration client or check reachability.") from error
    if already_ready:
        return "reused_running_subsystem"

    confirmation = "remote_configuration_ready"
    try:
        lnm.start_subsystem_pv(host, sdk.StreamPort.PERSONAL_VIDEO,
                               sockopt=sockopt, enable_mrc=False)
    except Exception as error:
        # Upstream _client.recv() reports a zero-byte read as a plain Exception.
        # bb922d6 completes START by closing the control socket. Since
        # 08c6e30 the viewer instead expects the status byte on that socket.
        if type(error) is not Exception or error.args != ("connection closed",):
            raise
        confirmation = "remote_configuration_ready_after_eof"
    else:
        # Older viewers return normally immediately after sending START. Only
        # viewers with the SYNC wire flag validated an ACK on this path.
        if getattr(getattr(sdk, "_PVCNT", None), "SYNC", None) == 0x10:
            return "start_ack"

    deadline = time.monotonic() + 3.0
    try:
        with lnm.ipc_rc(host, rc_port, sockopt=sockopt) as rc:
            while True:
                if rc.pv_get_subsystem_status():
                    return confirmation
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(.1, remaining))
    except Exception as error:
        raise RuntimeError(f"PV start had no acknowledgement and the Remote Configuration status query "
                           f"at {host}:{rc_port} failed: {error}") from error
    raise RuntimeError("PV start had no acknowledgement and the headset reported that its PV camera was not ready")
