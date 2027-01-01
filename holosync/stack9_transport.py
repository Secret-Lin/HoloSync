"""Read-only Stack9 subscriptions on the existing HoloSync protocol.

Motion and confirmation code never waits for a socket. A task owns exactly
one board. Slow viewers may skip old snapshots, never the final revision.
"""
import asyncio
from collections import deque
from ipaddress import ip_address
import threading

from websockets.asyncio.server import serve

from .scene import SceneError
from .server import CollaborationServer


class _Observers(CollaborationServer):
    def __init__(self, board):
        super().__init__()
        self.color_sort = board
        self._last_revision = {}

    def authorize_command(self, device, command):
        if command.get("type") not in ("snapshot", "color_sort_snapshot"):
            raise SceneError("Stack9 observer connection is read-only")

    def on_client_connection(self, device, socket, state):
        if state == "disconnected":
            self._last_revision.pop(id(socket), None)

    async def send(self, socket, message):
        if message.get("type") == "color_sort_snapshot":
            # A new subscriber may already have received a newer live
            # revision than the one queued for existing subscribers.
            revision = message["revision"]
            if revision < self._last_revision.get(id(socket), -1):
                return
            await super().send(socket, message)
            self._last_revision[id(socket)] = revision
        else:
            await super().send(socket, message)


class Stack9Transport:
    """Synchronous owner for a dedicated asynchronous subscription loop.

    With host=None there is no listener. An in-process replay may register
    fake subscribers before the first publish. No subscriber means no queue
    work or background thread in this mode.
    """
    def __init__(self, board, *, host=None, port=8765):
        if host is not None:
            if not isinstance(host, str):
                raise ValueError("Stack9 sharing requires an explicit local IP")
            address = ip_address(host)
            if address.is_unspecified or address.is_multicast or host == "255.255.255.255":
                raise ValueError("Stack9 sharing requires an explicit local unicast IP")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid Stack9 sharing port")
        self.service = _Observers(board)
        self.host, self.port = host, port
        self._thread = None
        self._ready = threading.Event()
        self._changed = threading.Condition()
        self._pending = deque(maxlen=16)
        self._issued = self._delivered = 0
        self._active = False
        self._failure = None

    def __enter__(self):
        if self._active or self._thread is not None:
            raise RuntimeError("Stack9 transport already used")
        self._active = True
        if self.host is not None:
            self._start()
        return self

    def _start(self):
        self._thread = threading.Thread(target=self._worker, name="stack9-observers", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._failure is not None:
            self._active = False
            raise RuntimeError(f"Stack9 sharing startup failed: {self._failure}") from self._failure

    def _worker(self):
        try:
            asyncio.run(self._run())
        except BaseException as exc:
            self._failure = exc
        finally:
            self._ready.set()
            with self._changed:
                self._changed.notify_all()

    async def _run(self):
        if self.host is None:
            await self._dispatch()
        else:
            async with serve(self.service.handle, self.host, self.port, max_size=65536, max_queue=16,
                             ping_interval=10, ping_timeout=10, close_timeout=2):
                await self._dispatch()

    async def _dispatch(self):
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._ready.set()
        while True:
            await self._wake.wait()
            self._wake.clear()
            while True:
                with self._changed:
                    if not self._pending:
                        if not self._active:
                            return
                        break
                    ticket, snapshot = self._pending.popleft()
                async with self.service.lock:
                    await self.service.broadcast_color_sort(snapshot)
                with self._changed:
                    self._delivered = ticket
                    self._changed.notify_all()

    def publish(self):
        """Enqueue detached board state. Subscribers never run on the caller."""
        with self._changed:
            if not self._active:
                raise RuntimeError("Stack9 transport is not active")
            if not self.service.color_sort_subscribers:
                return
            if self._thread is None:
                self._start()
            if self._failure is not None:
                raise RuntimeError("Stack9 broadcast failed") from self._failure
            snapshot = self.service.color_sort.snapshot()
            self._issued += 1
            self._pending.append((self._issued, snapshot))
            if len(self._pending) == 1:
                self._loop.call_soon_threadsafe(self._wake.set)

    def flush(self, timeout=5.):
        """Optional barrier for stopped offline tests only."""
        with self._changed:
            ticket = self._issued
            done = self._changed.wait_for(
                lambda: self._delivered >= ticket or self._failure is not None, timeout)
            if self._failure is not None:
                raise RuntimeError("Stack9 broadcast failed") from self._failure
            if not done:
                raise TimeoutError("Stack9 broadcast still pending")

    def __exit__(self, exc_type, *_):
        with self._changed:
            self._active = False
            if self._thread and self._failure is None:
                self._loop.call_soon_threadsafe(self._wake.set)
        if self._thread:
            self._thread.join()
        if self._failure is not None and exc_type is None:
            raise RuntimeError("Stack9 broadcast failed") from self._failure
