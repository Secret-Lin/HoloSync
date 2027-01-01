"""Run with python -m holosync.server. Local development only."""
import argparse
import asyncio
import json
import logging

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .scene import Scene, SceneError
from .tasks import TaskBoard
from .color_sort import ColorSortBoard, ColorSortError

LOG = logging.getLogger("holosync")


class CollaborationServer:
    def __init__(self, *, task_clock=None, task_participants=None, task_context=None,
                 color_sort_config=None):
        self.scene = Scene()
        self.clients = {}
        self.lock = asyncio.Lock()
        task_options = dict(task_context or {})
        if task_clock is not None:
            task_options["clock"] = task_clock
        if task_participants is not None:
            task_options["participants"] = task_participants
        self.task_board = TaskBoard(**task_options)
        self.task_subscribers = set()
        self.color_sort = ColorSortBoard(**(color_sort_config or {}))
        self.color_sort_subscribers = set()

    def authorize_command(self, device, command):
        """Optional deployment policy covering all command families."""
        pass

    def authorize_color_command(self, device, command):
        """Optional deployment policy. The generic experiment server is unchanged."""
        pass

    def on_client_connection(self, device, socket, state):
        """Called under the transport lock for accepted connections and subscriptions."""
        pass

    def _subscribe_color(self, device, socket):
        if device not in self.color_sort_subscribers:
            self.color_sort_subscribers.add(device)
            self.on_client_connection(device, socket, "color_subscribed")

    async def send(self, socket, message):
        await asyncio.wait_for(socket.send(json.dumps({"protocol_version": 1, **message})), 2)

    async def broadcast(self):
        # Called under lock: snapshot order follows scene revision order.
        results = await asyncio.gather(
            *(self.send(ws, self.scene.snapshot()) for ws in self.clients.values()),
            return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                LOG.warning("snapshot delivery failed: %s", result)

    async def broadcast_tasks(self):
        # Called under the same transport lock, but only opt-in task clients
        # receive these messages. Existing object-only clients are unchanged.
        snapshot = self.task_board.snapshot()
        results = await asyncio.gather(
            *(self.send(self.clients[name], snapshot) for name in self.task_subscribers if name in self.clients),
            return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                LOG.warning("task snapshot delivery failed: %s", result)

    async def broadcast_color_sort(self, snapshot=None):
        """A producer can hand off an immutable revision to the transport loop."""
        if snapshot is None:
            snapshot = self.color_sort.snapshot()
        results = await asyncio.gather(
            *(self.send(self.clients[name], snapshot)
              for name in self.color_sort_subscribers if name in self.clients),
            return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                LOG.warning("color-sort snapshot delivery failed: %s", result)

    async def poll_color_sort(self):
        async with self.lock:
            revision = self.color_sort.revision
            self.color_sort.poll()
            if self.color_sort.revision != revision:
                await self.broadcast_color_sort()

    async def poll_tasks(self):
        """Advance task expiry; simulations call this using their injected clock."""
        async with self.lock:
            if self.task_board.expire():
                await self.broadcast_tasks()

    async def update_task_context(self, **context):
        """Trusted in-process registration/world change, never a wire command."""
        async with self.lock:
            if self.task_board.set_context(**context):
                await self.broadcast_tasks()

    async def watch_tasks(self, interval=.1):
        """Wall-clock task lease watcher for the standalone server command."""
        while True:
            await asyncio.sleep(interval)
            await self.poll_tasks()
            await self.poll_color_sort()

    async def handle(self, socket):
        device = None
        try:
            hello = json.loads(await asyncio.wait_for(socket.recv(), 10))
            if not isinstance(hello, dict) or hello.get("type") != "hello" or hello.get("protocol_version") != 1:
                raise SceneError("expected protocol_version=1 hello")
            name = hello.get("device_id")
            if not isinstance(name, str) or not 1 <= len(name) <= 64:
                raise SceneError("device_id must be 1..64 characters")
            async with self.lock:
                if name in self.clients:
                    raise SceneError("device_id already connected")
                device = name
                self.clients[device] = socket
                self.on_client_connection(device, socket, "connected")
                await self.send(socket, self.scene.snapshot())
            async for raw in socket:
                request = None
                try:
                    command = json.loads(raw)
                    if not isinstance(command, dict):
                        raise SceneError("message must be an object")
                    request = command.get("request_id")
                    if not isinstance(request, str) or not 1 <= len(request) <= 128:
                        raise SceneError("request_id required (1..128 characters)")
                    if command.get("protocol_version") != 1:
                        raise SceneError("unsupported protocol version")
                    async with self.lock:
                        self.authorize_command(device, command)
                        action = command.get("type")
                        if isinstance(action, str) and action.startswith("task_"):
                            if device not in self.task_board.participants:
                                raise SceneError("device is not an authorized task participant")
                            self.task_subscribers.add(device)
                            if self.task_board.expire():
                                await self.broadcast_tasks()
                            if action == "task_snapshot":
                                await self.send(socket, self.task_board.snapshot())
                                continue
                            result = self.task_board.apply(device, command)
                            try:
                                await self.send(socket, {"type": "task_ack", "request_id": request,
                                                         "command_id": command.get("command_id"),
                                                         "task_revision": result["task_revision"], "task": result})
                            finally:
                                await self.broadcast_tasks()
                            continue
                        if isinstance(action, str) and action.startswith("color_"):
                            self.authorize_color_command(device, command)
                            if action == "color_sort_snapshot":
                                self._subscribe_color(device, socket)
                                await self.send(socket, self.color_sort.snapshot())
                                continue
                            if action == "color_observations":
                                result = self.color_sort.submit_observations(device, command)
                            elif action == "color_operation_start":
                                result = self.color_sort.start_operation(device, command.get("color"))
                            elif action == "color_operation_end":
                                result = self.color_sort.end_operation(device, command.get("operation_id"), command.get("reason"))
                            elif action == "color_operation_review":
                                result = self.color_sort.review_operation(device, command.get("operation_id"),
                                                                         command.get("decision"), command.get("reason"))
                            elif action == "color_manual_feedback":
                                result = self.color_sort.manual_feedback(device, command.get("object_id"),
                                                                        command.get("verdict"), command.get("confidence"),
                                                                        command.get("reason"))
                            elif action == "color_recover":
                                result = self.color_sort.recover_object(device, command.get("object_id"), command.get("reason"))
                            else:
                                raise ColorSortError("unknown color-sort command")
                            self._subscribe_color(device, socket)
                            try:
                                await self.send(socket, {"type": "color_ack", "request_id": request,
                                                         "result": result,
                                                         "revision": self.color_sort.revision})
                            finally:
                                await self.broadcast_color_sort()
                            continue
                        if command.get("type") == "snapshot":
                            await self.send(socket, self.scene.snapshot())
                            continue
                        result = self.scene.apply(device, command)
                        LOG.info("device=%s command=%s revision=%s", device, command["type"], self.scene.revision)
                        try:
                            await self.send(socket, {"type": "ack", "request_id": request,
                                                     "revision": self.scene.revision, "object": result})
                        finally:
                            # A committed mutation must reach observers even if its caller
                            # disconnects or times out before receiving the acknowledgement.
                            await self.broadcast()
                except (SceneError, ColorSortError, ValueError, TypeError) as exc:
                    await self.send(socket, {"type": "error", "request_id": request, "message": str(exc)})
        except (SceneError, ColorSortError, ValueError, TypeError) as exc:
            await self.send(socket, {"type": "error", "message": str(exc)})
        except (ConnectionClosed, TimeoutError):
            pass
        finally:
            if device is not None:
                async with self.lock:
                    self.clients.pop(device, None)
                    self.task_subscribers.discard(device)
                    self.color_sort_subscribers.discard(device)
                    self.on_client_connection(device, socket, "disconnected")
                    if self.task_board.disconnect(device):
                        await self.broadcast_tasks()
                    if self.scene.disconnect(device):
                        await self.broadcast()


async def run(host, port, color_sort_config=None):
    service = CollaborationServer(color_sort_config=color_sort_config)
    async with serve(service.handle, host, port, max_size=65536, max_queue=16,
                     ping_interval=10, ping_timeout=10):
        LOG.info("listening on ws://%s:%s", host, port)
        await service.watch_tasks()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--color-sort-config", help="JSON geometry and fusion settings for the cube-sorting workflow")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        color_config = None
        if args.color_sort_config:
            with open(args.color_sort_config, "r", encoding="utf-8") as stream:
                color_config = json.load(stream)
        asyncio.run(run(args.host, args.port, color_config))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
