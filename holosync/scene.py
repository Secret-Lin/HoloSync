"""Authoritative single-session state. Transport must serialize calls."""
from copy import deepcopy
import math
from uuid import uuid4

from .spatial import RigidTransform


class SceneError(ValueError):
    pass


def validate_pose(value):
    if not isinstance(value, dict):
        raise SceneError("pose must be an object")
    try:
        transform = RigidTransform(value["position"], value["rotation"])
        scale = value.get("scale", [1, 1, 1])
        if len(scale) != 3 or not all(math.isfinite(float(v)) and 0 < float(v) <= 100 for v in scale):
            raise ValueError("scale must be positive and <= 100")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise SceneError(str(exc)) from exc
    return {"position": list(transform.position), "rotation": list(transform.rotation),
            "scale": [float(v) for v in scale]}


class Scene:
    def __init__(self, session_id="desktop-demo"):
        self.session_id = session_id
        self.revision = 0
        self.objects = {}

    def snapshot(self):
        return {"type": "snapshot", "session_id": self.session_id,
                "frame_id": "ots_world", "revision": self.revision,
                "objects": deepcopy(list(self.objects.values()))}

    def apply(self, device_id, command):
        action = command.get("type")
        if action == "create":
            if len(self.objects) >= 1000:
                raise SceneError("scene object limit reached")
            if command.get("kind", "cube") not in ("cube", "sphere"):
                raise SceneError("unsupported object kind")
            obj = {"object_id": str(uuid4()), "kind": command.get("kind", "cube"),
                   "creator": device_id, "owner": None, "revision": 1,
                   "pose": validate_pose(command.get("pose"))}
            self.objects[obj["object_id"]] = obj
        elif action in ("acquire", "release", "update", "delete"):
            obj = self.objects.get(command.get("object_id"))
            if obj is None:
                raise SceneError("object not found")
            if command.get("expected_revision") != obj["revision"]:
                raise SceneError("stale object revision; request snapshot")
            if action == "acquire":
                if obj["owner"] not in (None, device_id):
                    raise SceneError("object is locked by another device")
                obj["owner"] = device_id
            else:
                if obj["owner"] != device_id:
                    raise SceneError("acquire object before modifying it")
                if action == "update":
                    obj["pose"] = validate_pose(command.get("pose"))
                elif action == "release":
                    obj["owner"] = None
                else:
                    del self.objects[obj["object_id"]]
            obj["revision"] += 1
        else:
            raise SceneError("unknown command")
        self.revision += 1
        return deepcopy(obj)

    def disconnect(self, device_id):
        changed = False
        for obj in self.objects.values():
            if obj["owner"] == device_id:
                obj["owner"] = None
                obj["revision"] += 1
                changed = True
        if changed:
            self.revision += 1
        return changed
