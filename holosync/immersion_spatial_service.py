"""WebSocket observer channel and localhost coordinator for spatial trials."""
import asyncio
import json
from contextlib import asynccontextmanager
from http import HTTPStatus
from pathlib import Path
import secrets
import sqlite3
import subprocess

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .immersion_service import decode
from .immersion_spatial import packed, writing, require


class Bridge:
    def __init__(self, session):
        self.session = session
        self.key = secrets.token_urlsafe(32)
        self.viewer = None

    async def headset(self, sock):
        s = self.session
        try:
            msg = decode(await asyncio.wait_for(sock.recv(), 12))
            if self.viewer is not None:
                await sock.send(packed(dict(type="busy")))
                return
            reply = s.connect(msg)
            self.viewer = sock
            await sock.send(packed(reply))
            async for raw in sock:
                await sock.send(packed(s.process(decode(raw, 262144))))
        except (ValueError, TypeError, KeyError, TimeoutError, OverflowError, RecursionError, sqlite3.Error) as exc:
            s.issue = "Check session and recording. " + (str(exc) if type(exc) is ValueError else type(exc).__name__)
            try:
                await sock.send(packed(dict(type="error", message="Check study configuration with researcher.")))
            except ConnectionClosed:
                pass
        except ConnectionClosed:
            pass
        finally:
            if self.viewer is sock:
                s.connected = False
                self.viewer = None
                with s.db:
                    s.event("disconnect")

    async def admin(self, sock):
        try:
            async for raw in sock:
                try:
                    m = decode(raw)
                    k = m.get("key")
                    if not isinstance(k, str) or not secrets.compare_digest(self.key.encode(), k.encode()):
                        await sock.close(1008, "Operator key")
                        return
                    if m["action"] != "status":
                        self.session.control(m["action"], m["count"])
                    state = dict(ok=True, **self.session.status())
                except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
                    state = dict(ok=False)
                await sock.send(packed(state))
        except ConnectionClosed:
            pass


def local_page(conn, request):
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return
    if request.path != "/":
        return conn.respond(HTTPStatus.NOT_FOUND, "")
    response = conn.respond(HTTPStatus.OK, Path(__file__).with_name("immersion_spatial_console.html").read_text("utf8"))
    del response.headers["Content-Type"]
    response.headers["Content-Type"] = "text/html; charset=utf-8"
    response.headers["Content-Security-Policy"] = ("default-src 'none'; frame-ancestors 'none'; style-src 'unsafe-inline';"
                                                   " script-src 'unsafe-inline'; connect-src ws://127.0.0.1:*")
    return response


@asynccontextmanager
async def endpoints(bridge, host="127.0.0.1", port=0, admin_port=0):
    s = bridge.session
    require(host == "127.0.0.1" or s.store.source in ("pilot", "selftest"), "Local simulation only")
    s.pair(f"ws://{host}:{port or 8796}")
    require(not admin_port or (admin_port != port and 1024 <= admin_port <= 65535 and admin_port != 8765),
            "Choose a different local admin port.")
    opt = dict(compression=None, close_timeout=2, max_queue=6)
    async with serve(bridge.headset, host, port, origins=[None], max_size=262144, **opt) as view:
        async with serve(bridge.admin, "127.0.0.1", admin_port, process_request=local_page, max_size=16384,
                         origins=[None, f"http://127.0.0.1:{admin_port}"], **opt) as admin:
            yield (f"ws://{host}:{view.sockets[0].getsockname()[1]}",
                   f"ws://127.0.0.1:{admin.sockets[0].getsockname()[1]}")


async def live(session, host, port, admin_port, pairing=None):
    if pairing is not None:
        status = session.status()
        require(session.store.source == "selftest" and not status["withdrawn"] and status["count"] < status["total"],
                "USB pairing requires an unfinished self-test. For another run, choose a new slot.")
    bridge = Bridge(session)
    async with endpoints(bridge, host, port, admin_port) as (url, dashboard):
        path = session.store.private / f"pair_{session.slot}.json"
        cfg = session.pair(url)
        if path.exists():
            require(json.loads(path.read_bytes()) == cfg,
                    "Pairing changed. Restore the previous Wi-Fi address and port for this slot.")
        else:
            with writing(path) as f:
                f.write(packed(cfg))
        if pairing is not None:
            try:
                print(await asyncio.to_thread(pairing, session.store.root, session.slot), flush=True)
            except subprocess.TimeoutExpired as exc:
                raise ValueError("USB pairing timed out. Check USB debugging and close the Quest app, then retry.") from exc
        print(f"{session.store.source} | {session.slot} | {url}\n"
              f"PC console  {dashboard.replace('ws:', 'http:')}/#{bridge.key}\nPairing file  {path}\n"
              "Ctrl+C after the headset receives Complete. Recording is resumable.", flush=True)
        last = None
        while True:
            s = session.status()
            flag = (s["connected"], s["count"], s["invalid"], s["paused"], s["withdrawn"],
                    s["approved"], s["warning"])
            if last != flag:
                print(f"Quest {'online' if s['connected'] else 'offline'} | {session.slot} | "
                      f"{s['count']}/{s['total']} | flagged {s['invalid']} | approved {s['approved']} {s['warning']}", flush=True)
                last = flag
            await asyncio.sleep(.5)
