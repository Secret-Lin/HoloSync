"""Dedicated one-Quest WebSocket. Other HoloSync servers stay read-only for Stack9."""
import asyncio
from contextlib import ExitStack
import json
import threading
import time

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .scene import Scene


class QuestTransport:
    def __init__(self, operator, host, port):
        self.op, self.host, self.port = operator,host,port
        self.thread = threading.Thread(target=self._worker,name="quest-stack9",daemon=True)
        self.ready = threading.Event()
        self.error = None
        self.scene = Scene()
        self._resources = ExitStack()

    def __enter__(self):
        if self.op.record_quest:
            from .quest_stack_record import QuestRecording
            op = self.op
            binding = op.display_poses if op.display_poses is not None else op.poses
            metadata = dict(mode=op.mode, layout=op.layout, ots_from_workcell=op.ots.tolist(),
                            mount_calibration_id=binding.spec["calibration_id"] if binding else None,
                            candidate=op.display_poses is not None or op.mode=="PREVIEW")
            op.recording = self._resources.enter_context(QuestRecording(op.root, metadata=metadata))
            print("Quest recording |", op.recording.folder, flush=True)
        try:
            from .quest_stack_operator import QuestAudit
            self.op.audit = self._resources.enter_context(QuestAudit(self.op.root))
            self.thread.start()
            if not self.ready.wait(12):
                raise TimeoutError("Quest receiver did not start")
            if self.error:
                raise RuntimeError(str(self.error)) from self.error
            print(f"Quest | ws://{self.host}:{self.port} | expected {self.op.quest_host}",flush=True)
            while not self.op.paired:
                code = input("Type the six digits shown in Quest (Q to cancel): ").strip()
                if code.lower()=="q":
                    raise KeyboardInterrupt
                if not self.op.pair(code):
                    print("No matching connected Quest. Check IP, device ID and current code.",flush=True)
            print("Paired | "+self.op.device,flush=True)
            self.publish()
            return self
        except BaseException:
            self._close()
            raise

    def _worker(self):
        try:
            asyncio.run(self._run())
        except BaseException as exc:
            self.error = exc
            self.op.write("link_error",message=str(exc))
            print("Quest link unavailable |",exc,flush=True)
        finally:
            self.ready.set()

    async def _run(self):
        from tools.quest_stack_vision import QuestStackVision
        self.loop = asyncio.get_running_loop()
        self.exit = asyncio.Event()
        self.wake = asyncio.Event()
        self.send_lock = asyncio.Lock()
        op = self.op
        receiver = QuestStackVision(self.host,op.quest_host,op.poses,op.layout["cube_side_m"],
             device_connection=op.connection, publish=op.observe, recorder=op,
             fixed_observations=op.fixed_observations, recording=op.recording,
             display_poses=op.display_poses, **op.ports)
        async with receiver as op.vision, serve(self.handle,self.host,self.port,max_size=16384,
                max_queue=4,ping_interval=3,ping_timeout=3,close_timeout=1,compression=None) as server:
            self.port = server.sockets[0].getsockname()[1]
            self.ready.set()
            preview_due = None
            while not self.exit.is_set():
                # Anchor preview reports to a clock. On Windows rounding every
                # 50 ms sleep to the next timer tick otherwise costs ~4 Hz.
                preview = op.mode == "PREVIEW" and op.show_markers and op.paired
                now = time.perf_counter()
                if not preview:
                    preview_due = None
                elif preview_due is None or preview_due < now:
                    preview_due = now + .05
                interval = preview_due-now if preview else .2
                try:
                    await asyncio.wait_for(self.wake.wait(),interval)
                    preview_due = None
                except TimeoutError:
                    if preview:
                        preview_due += .05
                self.wake.clear()
                peer = op.peer
                if peer is not None and op.subscribed is not None:
                    try:
                        await self._send(peer)
                    except (ConnectionClosed, TimeoutError, ValueError):
                        op.disconnect(peer)
                        await peer.close()
        op.vision = None

    def publish(self):
        # Never wait for a network operation in the control thread.
        if self.thread.is_alive() and not self.error:
            try:
                self.loop.call_soon_threadsafe(self.wake.set)
            except RuntimeError:
                pass

    def _close(self):
        if self.thread.is_alive() and hasattr(self,"exit"):
            try:
                self.loop.call_soon_threadsafe(self.exit.set)
                self.publish()
            except RuntimeError:
                pass
        if self.thread.ident is not None:
            self.thread.join(timeout=6.)
        archive, self.op.recording = self.op.recording, None
        self.op.audit = None
        self._resources.close()
        if archive is not None:
            s = archive.summary
            print(f"Quest archive | {s['frames_written']} RGB-D | {s['frames_with_ots']} OTS | "
                  f"dropped {s['frames_dropped']} frames, {s['events_dropped']} events", flush=True)
            if not s["frames_written"]:
                q = s.get("qcam", {})
                print(f"Quest QCAM | received {q.get('received',0)} | depth flag {q.get('with_depth_flag',0)} | "
                      f"validated {q.get('validated',0)} | idle closes {q.get('idle_closes',0)} | "
                      f"{s['error'] or s.get('last_invalid_record') or q.get('last_rejection') or 'See summary.json'}",
                      flush=True)

    def __exit__(self,kind,exc,tb):
        try:
            self.publish()
            if self.op.paired:
                time.sleep(.65)
        finally:
            self._close()

    async def _send(self, socket, msg=None):
        async with self.send_lock:
            if msg is None:
                if self.op.peer is not socket:
                    return
                msg = self.op.snapshot()
            encoded = json.dumps(dict(msg,protocol_version=1),allow_nan=False,separators=(",",":"))
            await asyncio.wait_for(socket.send(encoded),1.5)
            if self.op.recording is not None:
                self.op.recording.panel(msg)

    @staticmethod
    def _parse(text):
        message = json.loads(text)
        if not isinstance(message,dict) or message.get("protocol_version")!=1:
            raise ValueError("Expected HoloSync v1")
        return message

    async def handle(self, socket):
        op = self.op
        try:
            if socket.remote_address[0]!=op.quest_host or socket.request.headers.get("Origin") is not None:
                await socket.close(1008,"Only the configured native Quest client is allowed")
                return
            hello = self._parse(await asyncio.wait_for(socket.recv(),5))
            if hello.get("type")!="hello":
                raise ValueError("Expected hello")
            op.connect(socket,hello.get("device_id"))
            await self._send(socket,self.scene.snapshot())
            async for raw in socket:
                msg = self._parse(raw)
                req = msg.get("request_id")
                if not isinstance(req,str) or not 1<=len(req)<=128:
                    raise ValueError("Expected request_id")
                if msg.get("type")=="snapshot":
                    await self._send(socket,self.scene.snapshot())
                elif msg.get("type")=="color_sort_snapshot":
                    op.subscribe(socket)
                    await self._send(socket)
                else:
                    try:
                        receipt = op.receive(socket,msg)
                        while not receipt["consumed"] and time.monotonic()-receipt["received"]<.5:
                            await asyncio.sleep(.01)
                            if socket.close_code is not None:
                                break
                        if not op.expire(receipt):
                            raise ValueError("No live prompt. Check PC.")
                        await self._send(socket,dict(type="stack9_ack",request_id=req,
                                            message=msg["decision"]+" received. Check progress."))
                    except ValueError as exc:
                        await self._send(socket,dict(type="error",request_id=req,message=str(exc)))
                    self.wake.set()
        except (ConnectionClosed,TimeoutError):
            pass
        except (ValueError,TypeError) as exc:
            await socket.close(1008,str(exc)[:80])
        finally:
            op.disconnect(socket)
