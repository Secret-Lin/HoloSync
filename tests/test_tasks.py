import asyncio
from copy import deepcopy
import json
import unittest

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from holosync.tasks import TaskBoard, TaskError
from holosync.server import CollaborationServer


class TaskBoardTests(unittest.TestCase):
    def setUp(self):
        self.time = 100.
        self.board = TaskBoard(clock=lambda:self.time, session_id="test-session")
        self.serial = 0

    def command(self, kind, task=None, **extra):
        self.serial += 1
        command = {"type":kind,"command_id":str(self.serial),"task_session_id":"test-session",
                   "frame_id":"simulation_world_z_up","world_revision":1,"calibration_revision":1,
                   "observation_time":self.time,"expected_task_revision":task["task_revision"] if task else 0}
        if task: command["task_id"] = task["task_id"]
        command.update(extra)
        return command

    def propose(self, **extra):
        return self.board.apply("human-a",self.command("task_propose",target={"position":[.5,0,.6],"rotation":[0,0,0,1]},
                                                      marker_id="fixture-tag",operator_ready=True,**extra))

    def confirm(self, task, **extra):
        return self.board.apply("human-b",self.command("task_confirm",task,visual_alignment=True,touch_confirm=True,**extra))

    def accept(self, task):
        return self.board.apply("robot-sim",self.command("task_robot_accept",task))

    def test_two_humans_are_required_before_robot_can_execute(self):
        task=self.propose()
        with self.assertRaises(TaskError): self.accept(task)
        with self.assertRaises(TaskError):
            self.board.apply("human-a",self.command("task_confirm",task,visual_alignment=True,touch_confirm=True))
        task=self.confirm(task)
        self.assertEqual(task["status"],"ready")
        task=self.accept(task)
        self.assertEqual(task["status"],"executing")
        result=self.board.apply("robot-sim",self.command("task_robot_feedback",task,status="completed",force_n=4.2))
        self.assertEqual(result["status"],"completed")
        self.assertEqual(result["robot_feedback"]["force_n"],4.2)

    def test_visual_and_tactile_evidence_both_required(self):
        task=self.propose()
        for visual,touch in ((False,True),(True,False),(None,True)):
            with self.assertRaises(TaskError):
                self.board.apply("human-b",self.command("task_confirm",task,visual_alignment=visual,touch_confirm=touch))
        self.assertEqual(self.board.tasks[task["task_id"]],task)

    def test_idempotent_commands_do_not_repeat_and_payload_cannot_change(self):
        command=self.command("task_propose",target={"position":[.5,0,.6],"rotation":[0,0,0,1]},marker_id="tag",operator_ready=True)
        task=self.board.apply("human-a",command)
        command["request_id"]="new-transport-request"
        replay=self.board.apply("human-a",command)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(task["task_revision"],replay["task_revision"])
        self.assertEqual(len(self.board.tasks),1)
        command["target"]["position"][0]=.8
        with self.assertRaises(TaskError): self.board.apply("human-a",command)

    def test_retry_accept_after_expiry_returns_current_paused_state(self):
        task=self.confirm(self.propose(ttl_s=1))
        cmd=self.command("task_robot_accept",task)
        self.board.apply("robot-sim",cmd)
        self.time+=2
        replay=self.board.apply("robot-sim",cmd)
        self.assertEqual(replay["status"],"paused")
        self.assertFalse(replay["operator_ready"])

    def test_observation_time_rejects_stale_and_future_messages(self):
        for timestamp in (98.,101.,float('nan')):
            with self.assertRaises((TaskError,ValueError)):
                self.propose(observation_time=timestamp)
        self.assertFalse(self.board.tasks)

    def test_stale_revision_and_spatial_context_rejected(self):
        task=self.propose()
        for field,value in (("expected_task_revision",0),("calibration_revision",2),("world_revision",True),("task_session_id","old-session"),("frame_id","ots_world")):
            command=self.command("task_confirm",task,visual_alignment=True,touch_confirm=True)
            command[field]=value
            with self.assertRaises(TaskError): self.board.apply("human-b",command)
        self.assertEqual(self.board.tasks[task["task_id"]],task)

    def test_disconnect_requires_both_humans_to_confirm_again(self):
        task=self.accept(self.confirm(self.propose()))
        self.assertTrue(self.board.disconnect("human-b"))
        task=self.board.tasks[task["task_id"]]
        self.assertEqual(task["status"],"paused")
        task=self.confirm(task)
        with self.assertRaises(TaskError): self.accept(task)
        task=self.board.apply("human-a",self.command("task_ready",task,operator_ready=True))
        self.assertEqual(self.accept(task)["status"],"executing")

    def test_context_change_invalidates_task_and_cannot_be_sent_over_protocol(self):
        task=self.accept(self.confirm(self.propose()))
        self.assertTrue(self.board.set_context(calibration_revision=2))
        self.assertEqual(self.board.tasks[task["task_id"]]["status"],"invalidated")
        with self.assertRaises(TaskError): self.board.set_context(calibration_revision=1)
        with self.assertRaises(TaskError):
            self.board.apply("human-a",self.command("task_set_context",task,calibration_revision=2))

    def test_invalid_lease_does_not_partly_confirm_task(self):
        task=self.propose()
        with self.assertRaises(TaskError): self.confirm(task,ttl_s=-1)
        self.assertEqual(self.board.tasks[task["task_id"]],task)

    def test_force_feedback_nan_does_not_complete_task(self):
        task=self.accept(self.confirm(self.propose()))
        with self.assertRaises((TaskError,ValueError)):
            self.board.apply("robot-sim",self.command("task_robot_feedback",task,status="completed",force_n=float('nan')))
        self.assertEqual(self.board.tasks[task["task_id"]],task)

    def test_only_configured_robot_can_report_completion(self):
        task=self.accept(self.confirm(self.propose()))
        with self.assertRaises(TaskError):
            self.board.apply("human-a",self.command("task_robot_feedback",task,status="completed",force_n=1))
        with self.assertRaises(TaskError):
            self.board.apply("unregistered",self.command("task_pause",task))


class TaskWebSocketTests(unittest.IsolatedAsyncioTestCase):
    async def receive(self, socket, kind, request_id=None):
        async def find():
            while True:
                msg=json.loads(await socket.recv())
                if msg["type"]==kind and (request_id is None or msg.get("request_id")==request_id):
                    return msg
        return await asyncio.wait_for(find(),2)

    async def test_actual_websocket_two_user_task_and_legacy_isolation(self):
        clock=[10.]
        service=CollaborationServer(task_clock=lambda:clock[0],task_context={"session_id":"wire-test"})
        async with serve(service.handle,"127.0.0.1",0) as server:
            uri=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with connect(uri) as a, connect(uri) as b, connect(uri) as robot, connect(uri) as legacy:
                for ws,name in ((a,"human-a"),(b,"human-b"),(robot,"robot-sim"),(legacy,"legacy-observer")):
                    await ws.send(json.dumps({"protocol_version":1,"type":"hello","device_id":name}))
                    self.assertEqual((await self.receive(ws,"snapshot"))["objects"],[])
                await a.send(json.dumps({"protocol_version":1,"request_id":"subscribe","type":"task_snapshot"}))
                context=await self.receive(a,"task_snapshot")
                common={k:context[k] for k in ("task_session_id","frame_id","world_revision","calibration_revision")}
                async def action(ws,name,task=None,**extra):
                    command={"protocol_version":1,"request_id":name,"command_id":name,"type":name,
                             "expected_task_revision":task["task_revision"] if task else 0,
                             "observation_time":clock[0],**common,**extra}
                    if task: command["task_id"]=task["task_id"]
                    await ws.send(json.dumps(command))
                    return (await self.receive(ws,"task_ack",name))["task"]
                task=await action(a,"task_propose",target={"position":[.5,0,.6],"rotation":[0,0,0,1]},marker_id="tag",operator_ready=True,ttl_s=2)
                task=await action(b,"task_confirm",task,visual_alignment=True,touch_confirm=True)
                task=await action(robot,"task_robot_accept",task)
                self.assertEqual(task["status"],"executing")
                await legacy.send(json.dumps({"protocol_version":1,"request_id":"legacy-snapshot","type":"snapshot"}))
                # No task message was queued on the object-only connection.
                self.assertEqual(json.loads(await legacy.recv())["type"],"snapshot")
                clock[0]=13.
                await service.poll_tasks()
                while True:
                    expired=await self.receive(robot,"task_snapshot")
                    if expired["tasks"][0]["status"]=="paused": break
                self.assertFalse(expired["tasks"][0]["inspector_confirmed"])


if __name__=='__main__':
    unittest.main()
