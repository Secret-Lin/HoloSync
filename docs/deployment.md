# PC and station setup

Use an editable checkout with Python 3.12. Start with the two [offline examples](../README.md). This guide separates the standalone server, a headset-only rehearsal and a registered workcell. Each stage can be tested independently.

## 1. Choose a service

Use a dedicated, trusted lab LAN. The WebSocket and sensor protocols send unencrypted data. Bind to the intended private interface and limit incoming traffic to the paired devices. Only one service should own a given port.

| Endpoint on the PC | Use |
| --- | --- |
| TCP 8765 | WebSocket scene snapshots or the selected task service |
| TCP 5001 | Quest camera packets, including measured depth when available |
| UDP 42123 | Headset pose samples and clock synchronization |

For scene sharing, run `python -m holosync.server` on loopback or use `--host` with the PC address for LAN access. A Stack9 session runs its own service. Close the standalone server before starting it. The generic scene server cannot supply a Stack9 operator panel.

## 2. Rehearse the Quest interface

Prepare the [Unity project](../unity/README.md), set both addresses in the device configuration and restart the app. Use the optional RGB-D installation for camera-dependent workflows. These examples use PowerShell from the repository root.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[stack9]'
$pc = Read-Host 'PC IPv4 on the headset LAN'
$quest = Read-Host 'Quest IPv4 on the same LAN'
& $py -m tools.rizon_stack9_quest --demo --bind $pc --quest-host $quest
```

This opens the operator rehearsal with virtual targets. It receives headset data without contacting the robot or requesting an OTS mount. Exit with Ctrl+C. To inspect Quest camera input alone, start the following separate service.

```powershell
& $py -m tools.run_quest_color_sort --bind $pc --quest-host $quest --cube-size-mm 29.5 --preview
```

For HoloLens 2, use the [HL2 setup](../unity/README.md), the `hl2-rgbd` extra and an independently installed hl2ss viewer. Check the options with `python -m tools.run_hl2_color_sort --help`. Pass `--sdk-path` if the viewer is outside `external/hl2ss/viewer`. Use the physical size of your own objects.

## 3. Create a private station

```powershell
& $py -m tools.init_station --create
& $py -m tools.init_station --help
& $py -m tools.run_color_sort_hardware --help
```

The first command creates local worksheets once. It refuses to overwrite an existing station. A fresh template describes the general observer rig. The reference Stack9 installation uses three cameras and a 29.5 mm cube edge. Set actual serial numbers, camera count, dimensions and registrations in the private station. Keep the manifest, worksheets and hardware definitions consistent. Never copy the synthetic test positions into a motion profile.

1. Establish the optical tracking system (OTS) world and measure the workcell. Review the reference frame, axis map, scale and independent test points. See `tools/calibrate_workcell_ots.py`.
2. Register each fixed camera against that same reference. Use `tools/capture_color_sort_calibration.py`, `tools/prepare_tag_camera_points.py` and `tools/calibrate_color_sort_camera.py` as appropriate. Re-register a moved camera. Recheck every dependent registration when the OTS world changes.
3. Validate the workcell and camera worksheets before applying a station update. Inspect `python -m tools.init_station --json`. `--apply` processes completed calibration worksheets. The station status and the accepted motion profile are separate checks.
4. Install the [fusion backend](fusion.md). The Stack9 camera adapter uses its research estimator. A current observer binding in `configs/station.local.registrations/realsense-observer.json` must identify the rig and covariance files with their matching hashes. Historical file fallbacks refer to private records that are not distributed.
5. For OptiTrack, obtain the licensed NatNet SDK separately. Put its Python client modules including `NatNetClient.py` under `vendor/NatNetSDK/PythonClient/`. For the optional clock bridge put the required headers, x64 import library and DLL in `vendor/NatNetSDK/NativeClient/` alongside the supplied C++ adapter. Use `tools/build_natnet_clock_bridge.ps1` with Visual Studio C++ build tools. The separate `tools/build_fast_projection.ps1` builds the optional CPU projection helper.
6. Register the headset marker mount using `python -m tools.quest_stack_pose calibrate --help`. The mount, current OTS world and Unity session are distinct. Check the binding again after a restart. Use `--sensors` with the launcher to inspect registered overlays. The motion profile has additional prerequisites described in the [robot guide](robot.md).

## 4. Check the surveyed layout

After the station owner has supplied and reviewed the complete local profile, use the camera preflight. It reads the headset, OTS and cameras. The command below contains no motion option.

```powershell
& $py -m tools.rizon_stack9_quest --check --layout surveyed --bind $pc --quest-host $quest --twin-preview
```

A missing survey, model or registration is an incomplete installation. Retain the diagnostic and resolve the missing dependency locally. The separate `--record-quest` option stores headset images, poses and operator events in a private capture folder. Keep the entire session private, including checkpoints and screenshots.
