# Shared state and action boundaries

## Scene service

Use WebSocket protocol version 1. A client opens a connection with a unique device ID and receives an authoritative scene snapshot. The runnable example in [holosync/demo.py](../holosync/demo.py) shows creation, lease acquisition, updates, observation by the other client and deletion.

```json
{"type":"hello","protocol_version":1,"device_id":"desktop-example"}
```

Scene changes carry a request ID. An acknowledgement identifies the committed revision. A snapshot delivers the shared state. A client that edits an existing object must respect its lease and revision. A stale client should read the new snapshot before proposing a new change. The scene object lease and the per-layer evidence of a task are distinct.

## Frames and clocks

In HoloSync Python code a transform named `A_from_B` maps points from frame B to frame A. Translation is in metres and quaternion components are ordered x, y, z, w. Fields with explicit unit suffixes use the named unit. Robot, Unity, tracking and sensor axes must be converted using their adapters. The OTS layout uses its measured upward table normal. The camera workflow uses a registered local z-up workcell.

The headset pose service estimates the relation between device time and the PC clock. A sensor observation needs its capture time and a current world binding. A delivery timestamp cannot replace a missing exposure pose. A saved rigid mount does not define the Unity world across restarts.

## Stack9

The camera frontend produces observations. [Research fusion](fusion.md) estimates positions in the common frame. A track handle belongs to a currently observed object. Losing a handle need not erase a previously accepted layer. The task board keeps per-site progress, a separate operation history and evidence for updates. For example, moving a loose cube changes the proposed grasp while leaving the accepted layer count unchanged.

| Event | Consequence |
| --- | --- |
| Initial inventory | Establish the visible task and identify incomplete sites. A restored session checks the evidence attached to its checkpoint. |
| Proposed transfer | Select an eligible source and target using the current scene. Evaluate motion and obstacle constraints separately. |
| Preview | Send the proposed whole-arm animation or conflict location. A revised suggestion invalidates its old context. |
| Review | Check the named operation and affected site. A hidden lower layer and a positively observed removal are different events. |
| Operator report | A scoped response is bound to a prompt and task revision. Repeated votes from one source do not accumulate as independent evidence. |
| Completion | A final verdict closes the task. Full counts alone do not produce the verdict. |

**DONE** submits the requested observation or action report. **RESUME** and **RESUME ONE** are separate requests for continued or single-step execution when offered. They do not certify a clear workspace. A whole-task report may complete the task without producing a new camera measurement. The board records how that verdict was reached.

See [the board](../holosync/stack9_shared.py), [transport](../holosync/stack9_transport.py), [operator integration](../tools/stack9_takeover.py) and [offline tests](../tests/test_stack9_shared.py). The [example](../tools/demo_stack12.py) calls the board with synthetic measurements and has no actuator connection.
