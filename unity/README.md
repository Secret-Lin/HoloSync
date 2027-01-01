# HoloSync headset clients

Open **one device project at a time** in Unity Hub. Both projects use the local package [com.holosync.core](Packages/com.holosync.core/package.json). Keep the directory layout intact so the relative path in each manifest resolves. The shared package has no headset SDK dependency.

| Project | Unity editor | Device target | First scene |
| --- | --- | --- | --- |
| [QuestProject](QuestProject/Packages/manifest.json) | 6000.3.13f1 | Android, ARM64, IL2CPP | Create `Assets/Scenes/SampleScene.unity` |
| [HL2Project](HL2Project/Packages/manifest.json) | 2022.3.48f1c1 | UWP, ARM64, IL2CPP, Direct3D 11 | Generate `Assets/Scenes/HoloSyncHL2.unity` |

These are source templates. The manifests pin the package versions, and Unity generates the remaining project settings on first import. Supply the external packages, generate the scenes below, and configure your own endpoints and signing identity. The repository omits vendor packages, native libraries, prebuilt scenes, calibration data, signing files and installation packages. Use separate working copies if both editors need to import the shared package concurrently.

## Network and device identity

Start the matching PC service on an interface reachable from the device. Replace **both** occurrences of `pc.example.invalid` in the relevant example. The host placeholders cannot reach a real server. Use only the host name or address for `poseCollectorHost`. The three channels have different roles.

| Channel | Default | Purpose |
| --- | --- | --- |
| WebSocket | TCP 8765 | Shared scene, task snapshots and user actions |
| Pose telemetry | UDP 42123 | Head poses, tracking status and clock samples |
| Optional Quest QCAM | TCP 5001 | JPEG frames with a world context and optional DPT2 depth, sent to the WebSocket host |

Use a private test network for the unencrypted transports. Keep participant pairing codes, per-device JSON files, recordings and generated scenes with local settings out of version control. A loopback address in an Editor process refers to its PC. A headset requires the PC's LAN address.

## Quest 3

1. Install Android Build Support with the SDK, NDK and OpenJDK for **6000.3.13f1**. Open `QuestProject` and let Unity resolve the manifest. The project uses Meta XR Core and MR Utility Kit 201.0.0, Unity OpenXR 1.16.1, Unity OpenXR Meta 2.5.0, AR Foundation 6.5.0 and URP 17.3.0. Use these versions together. The camera adapter reads a version-specific exposure timestamp from MRUK.
2. Switch the active build profile to Android. Use IL2CPP, ARM64, linear color, the Input System package, Internet Access **Require**, and Vulkan as the first graphics API. The reference project used minimum Android API 32, target API 34 and application version `0.6.0`. Set your application identifier to `com.holosync.quest` for the default PC pairing tools. For a different identifier set `HOLOSYNC_QUEST_PACKAGE` on the PC to the same value.
3. Create a Universal Render Pipeline asset with a Universal Renderer and assign it under Graphics. Make the active Quality level use that pipeline too. Import **TMP Essential Resources** from the TextMeshPro menu. Confirm the default TMP font is assigned.
4. In XR Plug-in Management enable OpenXR for Android, the Meta Quest feature group and the Oculus Touch or Meta Quest Touch Plus controller profile. Use the Meta XR project setup tool to resolve remaining Android requirements. Enable passthrough and add a passthrough underlay for mixed reality. Confirm the center eye uses a transparent background.
5. Create an empty scene. Add a single Meta **OVRCameraRig** with an **OVRManager**, a center-eye camera and both controller anchors. Remove any separate default camera. Save as `Assets/Scenes/SampleScene.unity`. Choose **HoloSync → Install Quest Demo In Current Scene**. This creates the shared root, object prefabs, materials, pointer and control panel. Add the saved scene to the active Android build profile.
6. Set `serverHost` and `telemetryHost` on the generated **QuestSharedSpaceDemo** component or use the runtime override below. Save the scene. If camera input is required, install it before building. Use your own signing settings and Unity's Android Build profile to produce and deploy the app.

### Runtime override

Copy [holosync.example.json](QuestProject/holosync.example.json) outside the repository, fill in the PC addresses, and place it as `holosync.json` in `Application.persistentDataPath`. The Quest client reads this file on startup. A typical path for the example package is `/sdcard/Android/data/com.holosync.quest/files/holosync.json`. Restart after changes. The app creates a persistent device ID on first launch.

The normal operator panel expects **Stack9** snapshots. A generic scene server can connect without providing a task. In that case **WAITING FOR PC** is expected. Use the right thumbstick button to reconnect, A to recall or change the panel, and the left controller ray and trigger to select actions or drag the title. Keep physical actuation disabled during initial checks.

### Optional camera and measured depth

1. Enable the Meta OpenXR AR session and occlusion features. Configure the Android manifest and OVRManager to request the headset camera and Scene permissions (`horizonos.permission.HEADSET_CAMERA` and `com.oculus.permission.USE_SCENE`). Check that Internet access and passthrough are present in the merged manifest.
2. Start from the demo scene without a second camera access or environment depth provider. Choose **HoloSync → Install Optional Quest RGB-D**. Save the scene. The installer wires the passthrough camera, environment depth manager, source-sized UNORM16 compute shader, center-eye camera and QCAM sender. Leave the camera access component disabled in the saved scene. The sender enables it after selecting a supported resolution.
3. Use the same eye for RGB and depth (index 0 by default), hard occlusion, no mesh masks and no hand removal. Ensure the PC receiver listens on TCP 5001. Only fresh `stack9` or `perception_only` snapshots with `camera_ingress` set to `quest_qcam` invite transmission. The sender also requires valid tracking. The camera may request permission at startup even before a network invitation.
4. Check depth status and capture times on the PC. Missing timestamps, stale captures and mismatched eyes can leave RGB available without valid depth. The legacy object-detection overlays, separate connection UI, QR samples and raycast depth fallback are outside this distribution.

### Optional observation studies

An `immersion.json` file in the same persistent data directory selects the observation client on startup. It disables the normal task and camera clients, including when the configuration is invalid. Use the private pairing file generated by the matching PC study service. In the Editor, `HOLOSYNC_IMMERSION_CONFIG` can point directly to that file. Protocol 3 uses a rehearsal frame unless a calibrated transform is supplied. A calibrated run also requires its matching `immersion-panel.png`. Protocols 4, 5 and 6 select the gaze, delayed-response and immediate-response clients respectively. Finish pending submissions before changing participants. Remove the pairing file and restart to return to the operator panel.

## HoloLens 2

1. Install Unity **2022.3.48f1c1** with Universal Windows Platform Build Support, Visual Studio 2022 with UWP and C++ ARM64 support and Windows SDK **10.0.22621.0**. Keep Unity OpenXR at **1.12.1** and Microsoft Mixed Reality OpenXR at **1.11.1**.
2. Obtain Microsoft's Mixed Reality OpenXR Unity package separately. Before opening the project, embed the extracted package at `HL2Project/Packages/com.microsoft.mixedreality.openxr/` so that its `package.json` is directly inside that folder and declares version `1.11.1`. A package source that supplies this exact version can also resolve the manifest entry. Do not copy a vendor package into the public repository.
3. Open `HL2Project`, select UWP and enable the Input System when prompted. Copy [holosync.example.json](HL2Project/holosync.example.json) to `HL2Project/Assets/StreamingAssets/holosync.json` and fill in the two PC addresses. Leave `deviceId` empty for a per-installation ID. For a deployed app, `LocalState/holosync.json` overrides supplied fields at startup. An old override can take precedence after an update.
4. For collaboration and telemetry alone, leave the native sensor options disabled. For live sensor streaming complete the plugin steps below **before** configuring the project.
5. Run **HoloSync → HL2 → Configure Project**. The editor creates the HoloLens scene and configures the OpenXR loader, HoloLens feature group, Microsoft hand profile, ARM64 and Direct3D 11. If Unity restarts for the Input System, run the menu again. Check the scene, active target and your package identity.
6. When ready to deploy, use **HoloSync → HL2 → Export UWP ARM64**. Open the generated solution from `Builds/UWP` in Visual Studio. Use Release and ARM64, configure your own signing certificate and deploy to a paired device. The app starts with the task panel. Aim and pinch with the same tracked hand to select an action. Open then close the left hand to toggle the compact display.

### Optional hl2ss integration

The default configuration compiles without the native sensor plugin. To enable it, obtain a compatible [hl2ss](https://github.com/jdibenes/hl2ss) Unity distribution separately and follow its license and device setup instructions.

- Place its `hl2ss.cs` wrapper under `Assets/ThirdParty/hl2ss/`. The adapter uses `UpdateCoordinateSystem()` returning a Boolean, `RegisterNamedMutex`, `CheckForErrors` and the 13-Boolean `Initialize` overload.
- Copy matching ARM64 UWP plugins and importer settings to `Assets/ThirdParty/hl2ss/Plugins/WSA/`. The source setup used `hl2ss.dll`, `Microsoft.MixedReality.EyeTracking.dll` and `Microsoft.MixedReality.SceneUnderstanding.dll`. Restrict native plugins to the correct UWP platform and architecture.
- Add `HOLOSYNC_HL2SS` to the UWP scripting define symbols. Run **Configure Project** again to enable the sensor capability settings and manifest postprocessor. Review those capabilities for the streams you intend to use. Set `enableSensors` and the desired `enableResearchMode`, `enablePV` and `enableSpatialInput` fields in your local configuration. Research streams also require Research Mode on the headset.
- Start the matching PC receiver separately. A successful plugin initialization only indicates that the sensor service started. Verify received frames and world binding on the PC.

## Registration and checks

A physical headset requires a current, accepted `registration.json` in its persistent data directory for OTS-based spatial content. The file must match the generated device ID, current local world and pose frame (`unity_center_eye` on Quest or `hl2_spatial_locator` on HL2). A tracking-origin change can invalidate it. The bundled HL2 synthetic registration is only an Editor fixture. Headset-local perception does not establish an OTS registration.

After package resolution, close that project's Editor and run the following PowerShell command from the repository root with the matching Unity executable in `UNITY_EDITOR`. Change the project directory to test the other client.

```powershell
$project = (Resolve-Path .\unity\QuestProject).Path
& $env:UNITY_EDITOR -batchmode -nographics -projectPath $project -executeMethod CoreSafetyCheck.RunBatch -logFile -
```

Inspect `Artifacts/core-safety-check.txt` inside the selected project for `PASS`. This check covers local tracking, registration and clock request handling. It creates no device package. The Quest camera integration check uses `QuestTaskPanelCheck.RunBatch` after saving the optional sensor rig in the expected scene. Run with graphics enabled to include shader checks. The HL2 local-world check uses `HoloSync.HL2.Editor.HL2LocalWorldCheck.RunBatch` and a loopback UDP fixture.

The source release was checked with C# diagnostics against cached Editor, Android and UWP references. Fresh package resolution, Unity scene generation, native plugin integration, installation, frame timing and physical alignment still require validation on the target setup.
