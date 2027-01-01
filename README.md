# HoloSync

HoloSync shares a changing workcell between a mixed-reality headset, fixed cameras and a robot. The PC records what has been completed, decides which action remains valid and sends a whole-arm preview to the headset. An operator can report a change or take over a placement while the robot is stopped.

The example task is called **Stack9** in the source. It supports both three towers and four towers, with red, green and blue layers from bottom to top. The four-tower workflow uses twelve cubes.

## Start without hardware

Use a Git checkout and Python 3.12. From PowerShell, run the following in a new working directory.

```powershell
git clone --recurse-submodules https://github.com/Secret-Lin/HoloSync.git
Set-Location HoloSync
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[calibration]'
& $py -m holosync.dual_sim
& $py -m tools.demo_stack12
```

* **Two clients** start a temporary loopback WebSocket service. They exchange poses through separate coordinate frames. See [Offline outputs](#offline-outputs) to inspect the replay.
* **Twelve cubes** feed synthetic observations into the shared task board. An operator contributes the fourth green layer. Removing a completed blue layer changes the counts from (4, 4, 4) to (4, 4, 3). Replacing it and verifying the scene finishes the task. This example exercises state changes only.

### Offline outputs

The first command writes `artifacts/dual_sim/replay.html` and `report.json`. The second prints progress in the terminal. Both examples work without a robot, a headset, vendor SDKs or an external fusion checkout.

## Deployment map

| Need | Where to start |
| --- | --- |
| A shared scene with two clients | `python -m holosync.server` in one terminal and `python -m holosync.demo` in another |
| Registered cameras, world coordinates and headsets | [PC and station setup](docs/deployment.md) |
| Quality-adaptive fusion | [Fusion guide](docs/fusion.md) and the [data_fusion submodule](https://github.com/Secret-Lin/data_fusion) |
| Quest and HoloLens 2 | [Unity sources, package versions and scene setup](unity/README.md) |
| Stacking, takeover and motion preview | [Task protocol](docs/protocol.md) and [Rizon integration](docs/robot.md) |
| Four separate observer protocols | [Observer sessions and private input requirements](docs/immersion.md) |

The source templates preserve the interface between perception, task state, display and execution. The robot integration targets a specific lab installation. A fresh clone has example identities and synthetic layouts. It has no authority to operate a physical station. Keep the original workstation setup intact until a new installation has been commissioned independently.

## Checks

For the full Python suite install the test extras. With the fusion submodule initialized, also install the compatible GTSAM Python bindings described in the [fusion guide](docs/fusion.md). Device-independent tests use the loopback interface. Tests that require private station surveys or archived sessions skip when those files are absent.

```powershell
& $py -m pip install -e '.[test]'
& $py -m unittest discover -s tests -v
& $py -m tools.check_research_fusion
```

A GitHub source ZIP omits the linked backend. In a Git clone, run `git submodule update --init external/data_fusion` to restore the recorded revision. The optional built-in estimator is available only on routes that implement it.

## Scope and licensing

[MIT](LICENSE) covers the HoloSync source here. The separate backend and vendor dependencies retain their respective licenses. Obtain Unity packages, camera SDKs and Flexiv resources separately. No paper sources, study responses, question banks, sensor recordings, device secrets, local calibration files, binaries or headset installers are distributed in this repository.
