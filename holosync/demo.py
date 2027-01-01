"""Two simulated devices exercise the real WebSocket protocol, without hardware."""
import argparse
import asyncio
import json
import math
from uuid import uuid4

from websockets.asyncio.client import connect

from .spatial import RigidTransform


async def receive(socket, kind):
    while True:
        message = json.loads(await asyncio.wait_for(socket.recv(), 5))
        if message["type"] == "error":
            raise RuntimeError(message["message"])
        if message["type"] == kind:
            return message


async def hello(socket, device):
    await socket.send(json.dumps({"type": "hello", "protocol_version": 1, "device_id": device}))
    return await receive(socket, "snapshot")


async def command(socket, kind, **fields):
    await socket.send(json.dumps({"protocol_version": 1, "request_id": str(uuid4()),
                                  "type": kind, **fields}))
    return await receive(socket, "ack")


async def exercise(uri):
    suffix = uuid4().hex[:8]
    # T_O_WB: B origin translated 2 m and rotated 90 degrees about Y.
    registration_b = RigidTransform((2, 0, 0), (0, math.sin(math.pi/4), 0, math.cos(math.pi/4)))
    async with connect(uri) as a, connect(uri) as b:
        await hello(a, "desktop-a-" + suffix)
        await hello(b, "desktop-b-" + suffix)
        ack = await command(a, "create", pose={"position": [1, 0, 3], "rotation": [0, 0, 0, 1]})
        obj = ack["object"]
        snapshot_b = await receive(b, "snapshot")
        assert any(item["object_id"] == obj["object_id"] for item in snapshot_b["objects"])
        local_b = registration_b.inverse().point(obj["pose"]["position"])
        moved_b = tuple(v + d for v, d in zip(local_b, (0.5, 0, 0)))
        global_position = registration_b.point(moved_b)
        ack = await command(b, "acquire", object_id=obj["object_id"], expected_revision=obj["revision"])
        ack = await command(b, "update", object_id=obj["object_id"], expected_revision=ack["object"]["revision"],
                            pose={"position": global_position, "rotation": [0, 0, 0, 1]})
        while True:
            snapshot_a = await receive(a, "snapshot")
            if snapshot_a["revision"] >= ack["revision"]:
                break
        observed = next(item for item in snapshot_a["objects"] if item["object_id"] == obj["object_id"])
        assert all(abs(x-y) < 1e-9 for x, y in zip(observed["pose"]["position"], (1, 0, 2.5)))
        await command(b, "delete", object_id=obj["object_id"], expected_revision=ack["object"]["revision"])
        print("PASS: A created; B transformed and moved; A received global position (1, 0, 2.5); deleted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default="ws://127.0.0.1:8765")
    asyncio.run(exercise(parser.parse_args().uri))
