"""Offline transport checks. No real WebSocket listener or device."""
import asyncio
from contextlib import asynccontextmanager
import json
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from holosync.color_sort import ColorSortBoard
from holosync.server import CollaborationServer
from holosync.stack9_transport import Stack9Transport


class Peer:
    def __init__(self, *commands):
        self.commands = commands
        self.messages = []

    async def send(self, raw):
        self.messages.append(json.loads(raw))

    async def recv(self):
        return json.dumps(dict(type="hello", protocol_version=1, device_id="human-a"))

    async def __aiter__(self):
        for i, command in enumerate(self.commands):
            yield json.dumps(dict(protocol_version=1, request_id=str(i), **command))


def subscribe(tx, device, socket):
    tx.service.clients[device] = socket
    tx.service._subscribe_color(device, socket)


class TransportTests(unittest.TestCase):
    def test_no_listener_or_worker_without_opt_in(self):
        board = ColorSortBoard()
        with patch("holosync.stack9_transport.serve") as listen, Stack9Transport(board) as tx:
            self.assertIs(tx.service.color_sort, board)
            self.assertIsInstance(tx.service, CollaborationServer)
            tx.publish()
            tx.flush()
            self.assertIsNone(tx._thread)
            listen.assert_not_called()
        with self.assertRaises(RuntimeError):
            tx.publish()

    def test_two_observers_receive_same_order_and_shutdown_flushes(self):
        board = ColorSortBoard()
        first, second, other = Peer(), Peer(), Peer()
        with Stack9Transport(board) as tx:
            subscribe(tx,"first",first)
            subscribe(tx,"second",second)
            tx.service.clients["not-subscribed"] = other
            tx.publish()
            board.start_operation("human-a","green")
            tx.publish()
        self.assertFalse(tx._thread.is_alive())
        self.assertEqual(first.messages, second.messages)
        self.assertEqual([m["revision"] for m in first.messages],[0,1])
        self.assertEqual([len(m["operations"]) for m in first.messages],[0,1])
        self.assertTrue(all(m["protocol_version"]==1 and m["type"]=="color_sort_snapshot"
                            and m["color_sort_session_id"]==board.session_id for m in first.messages))
        self.assertEqual(other.messages, [])

    def test_station_confirmation_broadcasts_terminal_evidence_without_motion_grant(self):
        from holosync.stack9_shared import Stack9Session

        layout = dict(sites=[dict(id=f"S{i}") for i in range(1, 5)],
                      layers_bottom_to_top=["red", "green", "blue"], frame="ots_world",
                      cube_side_m=.0295, calibration_id="test")
        first, second = Peer(), Peer()
        conflicts = ["S3 green occluded"]
        with TemporaryDirectory() as root, Stack9Session(root, layout) as session:
            subscribe(session.transport, "first", first)
            subscribe(session.transport, "second", second)
            session.update("HUMAN_TAKEOVER", holds=conflicts)
            question = session.ask(1.)
            session.confirm(question, 2.)
        self.assertEqual(first.messages, second.messages)
        self.assertEqual(len(first.messages), 3)
        self.assertFalse(first.messages[1]["complete"])
        self.assertTrue(first.messages[2]["complete"])
        task = first.messages[2]["stack9"]
        self.assertEqual(task["status"], "COMPLETE")
        self.assertEqual(task["verification"], "HUMAN_CONFIRMED")
        self.assertEqual(task["held_conflicts"], conflicts)
        self.assertEqual(task["human_evidence"]["question"], question)
        self.assertFalse(task["camera_consensus"])
        self.assertFalse(task["motion_authorized"])
        self.assertFalse(task["entry_authorized"])

    def test_slow_observer_does_not_block_producer_and_final_revision_survives(self):
        entered = threading.Event()
        release = threading.Event()

        class Slow(Peer):
            async def send(self, raw):
                entered.set()
                while not release.is_set():
                    await asyncio.sleep(.005)
                await super().send(raw)

        board, client = ColorSortBoard(), Slow()
        with Stack9Transport(board) as tx:
            subscribe(tx,"slow",client)
            try:
                tx.publish()
                self.assertTrue(entered.wait(1.))
                for _ in range(50):
                    board.revision += 1
                    tx.publish()
                self.assertFalse(client.messages)
                with self.assertRaises(TimeoutError):
                    tx.flush(timeout=.01)
            finally:
                release.set()
            tx.flush()
            revisions = [m["revision"] for m in client.messages]
            self.assertEqual(revisions,sorted(set(revisions)))
            self.assertLess(len(revisions),51)
            self.assertEqual((revisions[0],revisions[-1]),(0,50))

    def test_bad_peer_does_not_block_other_observers(self):
        class Broken(Peer):
            async def send(self, raw):
                raise ConnectionError("gone")

        client = Peer()
        with self.assertLogs("holosync",level="WARNING"), Stack9Transport(ColorSortBoard()) as tx:
            subscribe(tx,"broken",Broken())
            subscribe(tx,"observer",client)
            tx.publish()
        self.assertEqual(len(client.messages),1)

    def test_explicit_binding_lifetime_and_failure(self):
        events = []

        @asynccontextmanager
        async def fake_serve(handler,host,port,**kwargs):
            events.append((handler,host,port))
            yield
            events.append("closed")

        with patch("holosync.stack9_transport.serve",fake_serve):
            with Stack9Transport(ColorSortBoard(),host="127.0.0.1",port=9876) as tx:
                self.assertEqual(events,[(tx.service.handle,"127.0.0.1",9876)])
                tx.publish()
            self.assertEqual(events[-1],"closed")
            self.assertFalse(tx._thread.is_alive())
        with patch("holosync.stack9_transport.serve",side_effect=OSError("busy")):
            with self.assertRaisesRegex(RuntimeError,"busy"):
                with Stack9Transport(ColorSortBoard(),host="127.0.0.1"):
                    self.fail("bind errors must occur before the caller enters")

    def test_invalid_bind_addresses(self):
        for host in ("0.0.0.0","::","224.0.0.10","255.255.255.255","", "localhost"):
            with self.subTest(host=host),self.assertRaises(ValueError):
                Stack9Transport(ColorSortBoard(),host=host)
        for port in (0,True,65536):
            with self.assertRaises(ValueError):
                Stack9Transport(ColorSortBoard(),port=port)


class ObserverProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_requests_read_only_across_protocols(self):
        board = ColorSortBoard()
        peer = Peer(dict(type="color_sort_snapshot"),dict(type="color_operation_start",color="blue"),
                    dict(type="color_manual_feedback",verdict="fail"),dict(type="task_confirm"),
                    dict(type="create",pose=dict(position=[0,0,0],rotation=[0,0,0,1])),
                    dict(type="color_confirm_task",verdict="COMPLETE"),dict(type="snapshot"))
        with Stack9Transport(board) as tx:
            await tx.service.handle(peer)
            self.assertEqual([m["type"] for m in peer.messages],
                             ["snapshot","color_sort_snapshot"]+["error"]*5+["snapshot"])
            self.assertTrue(all("read-only" in m["message"] for m in peer.messages[2:-1]))
            self.assertFalse(tx.service.clients)
            self.assertFalse(tx.service.color_sort_subscribers)
            self.assertEqual(tx.service.scene.revision,0)
            self.assertEqual(board.revision,0)

    async def test_queued_snapshot_does_not_roll_back_new_subscriber(self):
        board, peer = ColorSortBoard(), Peer()
        with Stack9Transport(board) as tx:
            old = board.snapshot()
            board.start_operation("human-a","green")
            subscribe(tx,"late",peer)
            await tx.service.send(peer,board.snapshot())
            await tx.service.broadcast_color_sort(old)
            self.assertEqual([m["revision"] for m in peer.messages],[1])

    async def test_generic_collaboration_server_keeps_write_support(self):
        peer = Peer(dict(type="color_operation_start",color="blue"))
        await CollaborationServer().handle(peer)
        self.assertEqual([m["type"] for m in peer.messages],["snapshot","color_ack","color_sort_snapshot"])
        self.assertEqual(peer.messages[-1]["operations"][0]["color"],"blue")
