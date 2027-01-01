using System;
using System.Reflection;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

public static class QuestTrackMarkerCheck
{
    private static void Require(bool condition, string reason)
    {
        if (!condition) throw new InvalidOperationException("Quest track marker: " + reason);
    }

    private static void SetProperty(object owner, string name, object value) =>
        owner.GetType().GetProperty(name).GetSetMethod(true).Invoke(owner, new[] { value });

    public static string Run() => Run(false);

    public static string Run(bool renderPixels)
    {
        var scene = EditorSceneManager.NewPreviewScene();
        try
        {
            var root = new GameObject("Quest registered workbench test");
            SceneManager.MoveGameObjectToScene(root, scene);
            var transport = root.AddComponent<SharedSceneClient>();
            transport.deviceId = "quest-test";
            SetProperty(transport, "IsReady", true);
            var client = ColorSortClient.Ensure(transport);
            var panel = ColorSortPanel.Create(root.transform, client);
            var reporter = root.AddComponent<PoseTelemetryReporter>();
            SetProperty(reporter, "DeviceId", transport.deviceId);
            SetProperty(reporter, "WorldId", "current-quest-world");
            reporter.trackingFrame = root.transform;
            var registration = root.AddComponent<FileRegistrationProvider>();
            registration.enabled = false;
            registration.allowSynthetic = false;
            registration.expectedWorldId = reporter.WorldId;
            registration.expectedDeviceId = reporter.DeviceId;
            registration.expectedPoseFrameId = "unity_center_eye";
            var otsFromLocal = new Pose(new Vector3(.4f, -.1f, .6f), Quaternion.Euler(8, 71, -3));
            SetProperty(registration, "Status", RegistrationStatus.Valid);
            SetProperty(registration, "GlobalFromLocal", otsFromLocal);
            var material = AssetDatabase.LoadAssetAtPath<Material>("Assets/HoloSync/Materials/Ray.mat");
            Require(material != null, "missing scene ray material");
            var marker = QuestTrackMarker.Create(root.transform, material);
            var track = new ColorSortTrack {
                object_id = "cube-test", color = "blue", status = "available", quality = .9f, last_seen = 42,
                observation_age_s = .1, position = new float[] { 1, 1, 1 }, world_position = new float[] { .1f, .2f, .3f }
            };
            var ctx = new ColorSortWorldContext { mode = "ots", frame_id = "ots_world", units = "m",
                coordinate_convention = "right_handed_y_up", transform_available = true, calibration_id = "bridge" };
            var snapshot = new ColorSortSnapshot {
                protocol_version = 1, type = "color_sort_snapshot", color_sort_session_id = "one",
                frame_id = "workcell_z_up", revision = 1, observed_at_s = 42, scene_age_s = .1, scene_fresh = true,
                tracks = new[] {track}, operations = new ColorSortOperation[0], world_context = ctx,
                progress = new ColorSortCounts(), goal = new ColorSortCounts(),
                fusion_audit = new ColorSortFusionAudit { scene_max_age_s = .75 }
            };
            void Accept() => Require(client.State.Accept(snapshot, Time.realtimeSinceStartupAsDouble), "fixture snapshot rejected");
            void Refresh(bool visible = true, bool tracked = true) => marker.Refresh(panel, visible, tracked, registration, reporter);
            void Hidden(string message) { Refresh(); Require(!marker.gameObject.activeSelf, message); }
            Accept();
            CheckCameraInvitation(root.transform, client, snapshot);
            CheckWorldLockedCameraPacket(root.transform, reporter);
            panel.Refresh();
            Hidden("showed without selecting a track");
            Require(marker.Status == "select a track", "missing selection diagnostic: " + marker.Status);
            typeof(ColorSortPanel).GetMethod("Activate", BindingFlags.Instance | BindingFlags.NonPublic)
                .Invoke(panel, new object[]{ "track" });
            Refresh();
            Require(marker.gameObject.activeSelf, "registered OTS point not shown");
            var expected = Quaternion.Inverse(otsFromLocal.rotation) * (new Vector3(.1f, .2f, -.3f) - otsFromLocal.position);
            Require(Vector3.Distance(expected, marker.transform.position) < 1e-5f, "wrong inverse mapping or handedness");
            Require(marker.GetComponentsInChildren<Collider>().Length == 0, "marker intercepts input");
            Require(marker.GetComponentInChildren<TextMesh>().text.Contains("cube-test"), "marker label missing handle");
            Refresh(false); Require(!marker.gameObject.activeSelf, "visible on hidden panel");
            Refresh(true, false); Require(!marker.gameObject.activeSelf, "visible after tracking loss");
            SetProperty(registration, "Status", RegistrationStatus.Invalid); Hidden("missing registration");
            SetProperty(registration, "Status", RegistrationStatus.Valid);
            registration.expectedWorldId = "old-quest-world"; Hidden("wrong Quest world");
            registration.expectedWorldId = reporter.WorldId; registration.allowSynthetic = true; Hidden("synthetic registration");
            registration.allowSynthetic = false;
            ctx.transform_available = false; Hidden("missing OTS bridge"); ctx.transform_available = true;
            snapshot.world_context = null; Hidden("legacy snapshot without OTS mapping"); snapshot.world_context = ctx;
            snapshot.frame_id = "headset_local_world"; ctx.mode = "headset_local"; Hidden("foreign headset world");
            ctx.frame_id = snapshot.frame_id;
            ctx.device_id = reporter.DeviceId;
            ctx.local_world_id = reporter.WorldId;
            ctx.sensor_world_revision = QuestCameraBinaryTcpStreamer.SensorWorldRevision;
            ctx.tracking_valid = true;
            var oldWorldPoint = track.world_position;
            track.world_position = null;
            marker.Refresh(panel, true, true, null, reporter);
            Require(marker.gameObject.activeSelf && Vector3.Distance(marker.transform.position, new Vector3(1, 1, -1)) < 1e-5f,
                "local camera center must use this Quest world and convert handedness exactly once without OTS");
            ctx.local_world_id = "other"; Hidden("local point from prior Quest world"); ctx.local_world_id = reporter.WorldId;
            ctx.device_id = "other"; Hidden("local point from other Quest"); ctx.device_id = reporter.DeviceId;
            ctx.sensor_world_revision++; Hidden("local point from different tracking revision"); ctx.sensor_world_revision--;
            ctx.tracking_valid = false; Hidden("local camera tracking invalid");
            ctx.frame_id = "ots_world";
            track.world_position = oldWorldPoint;
            snapshot.frame_id = "workcell_z_up"; ctx.mode = "ots";
            track.world_position[0] = float.NaN; Hidden("NaN OTS point"); track.world_position[0] = .1f;
            track.last_seen = 38; Hidden("old per-track exposure"); track.last_seen = 42;
            track.observation_age_s = 2; Hidden("stale individual track"); track.observation_age_s = .1;
            snapshot.scene_fresh = false; Hidden("stale scene"); snapshot.scene_fresh = true;
            SetProperty(transport, "IsReady", false); Hidden("disconnected"); SetProperty(transport, "IsReady", true);
            snapshot.tracks = new ColorSortTrack[0]; Hidden("vanished handle");
            snapshot.tracks = new[] { track };
            var replacement = JsonUtility.FromJson<ColorSortSnapshot>(JsonUtility.ToJson(snapshot));
            replacement.color_sort_session_id = "two";
            Require(client.State.Accept(replacement, Time.realtimeSinceStartupAsDouble), "new session rejected");
            Hidden("old selection reused when another session reused the ID");
            if (renderPixels) CheckPixels(scene, root.transform, panel, client, marker, reporter);
            return "PASS: Quest selected-center marker, own camera world, nonidentity OTS mapping, stale/foreign/missing inputs hidden"
                + (renderPixels ? "; opaque occluder and marker pixels verified on left/right, stale pixels cleared" : "");
        }
        finally { EditorSceneManager.ClosePreviewScene(scene); }
    }

    private static void CheckCameraInvitation(Transform root, ColorSortClient client, ColorSortSnapshot snapshot)
    {
        const long rgbXrNs = 2_000_000_000L;
        void CheckTime(long rgb, long depth, double bound, double now, string status, double expected = 0)
        {
            var actual = QuestCameraBinaryTcpStreamer.CheckTaskDepthTimes(rgb, depth, 10, bound, now, out double timestamp);
            Require(actual == status && Math.Abs(timestamp - expected) < 1e-9,
                $"depth pair expected {status} at {expected}, got {actual} at {timestamp}");
        }
        CheckTime(0, rgbXrNs, 9, 10, "rgb_timestamp_missing");
        CheckTime(rgbXrNs, 0, 9, 10, "timestamp_missing");
        CheckTime(rgbXrNs, rgbXrNs + 150_000_001, 9, 10.2, "pair_skew");
        CheckTime(rgbXrNs, rgbXrNs - 150_000_000, 9.9, 10, "before_world_binding");
        CheckTime(rgbXrNs, rgbXrNs + 1_000_000, 9, 10, "future_capture");
        CheckTime(rgbXrNs, rgbXrNs, 9, 10.51, "stale_capture");
        CheckTime(rgbXrNs, rgbXrNs + 150_000_000, 9, 10.2, "qualified", 10.15);

        var cameraObject = new GameObject("Camera invitation test");
        cameraObject.transform.SetParent(root, false);
        cameraObject.SetActive(false);
        var camera = cameraObject.AddComponent<QuestCameraBinaryTcpStreamer>();
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        typeof(QuestCameraBinaryTcpStreamer).GetField("taskClient", flags).SetValue(camera, client);
        var requested = typeof(QuestCameraBinaryTcpStreamer).GetMethod("TaskCameraRequested", flags);
        bool Invited() => (bool)requested.Invoke(camera, null);
        Require(!Invited(), "ordinary workcell must not request Quest camera");
        snapshot.task_mode = "perception_only";
        snapshot.scene_fresh = false;
        Require(!Invited(), "perception without requested Quest source must not open camera");
        snapshot.camera_ingress = "quest_qcam";
        Require(Invited(), "initial empty camera snapshot must start capture");
        snapshot.task_mode = "stack9";
        Require(Invited(), "Stack9 invitation must work while scene_fresh is false");
        snapshot.camera_ingress = "";
        Require(!Invited(), "Stack9 without an explicit invitation must not start camera");
        snapshot.camera_ingress = "quest_qcam";
        double received = client.State.ReceivedAt;
        SetProperty(client.State, "ReceivedAt", received - 3.0);
        Require(!Invited(), "stale invitation must stop camera");
        SetProperty(client.State, "ReceivedAt", received);
        snapshot.task_mode = "perception_only";
        snapshot.observation_method = "quest_rgb_known_size";
        Require(ColorSortPanel.ProgressText(snapshot, true).Contains("RGB size est."), "monocular point must be labelled");
        snapshot.observation_method = "quest_rgbd";
        Require(ColorSortPanel.ProgressText(snapshot, true).Contains("RGB-D"), "measured depth must be labelled");
        snapshot.camera_ingress = snapshot.task_mode = snapshot.observation_method = null;
        snapshot.scene_fresh = true;
    }

    private static void CheckWorldLockedCameraPacket(Transform root, PoseTelemetryReporter reporter)
    {
        var owner = new GameObject("Quest camera frame under MRUK world lock");
        owner.SetActive(false);
        owner.transform.SetParent(root, false);
        var rig = owner.AddComponent<OVRCameraRig>();
        var space = new GameObject("TrackingSpace").transform;
        space.SetParent(owner.transform, false);
        space.SetPositionAndRotation(new Vector3(.22f, .984f, -.13f), Quaternion.Euler(9, 33, -4));
        SetProperty(rig, "trackingSpace", space);
        var demo = owner.AddComponent<QuestSharedSpaceDemo>();
        demo.rig = rig;
        var sensor = owner.AddComponent<Meta.XR.PassthroughCameraAccess>();
        var resolution = new Vector2Int(800, 600);
        SetProperty(sensor, "CurrentResolution", resolution);
        SetProperty(sensor, "Intrinsics", new Meta.XR.PassthroughCameraAccess.CameraIntrinsics {
            FocalLength = new Vector2(420, 420), PrincipalPoint = new Vector2(400, 300),
            SensorResolution = resolution, LensOffset = Pose.identity
        });
        var stream = owner.AddComponent<QuestCameraBinaryTcpStreamer>();
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        var type = stream.GetType();
        type.GetField("cameraAccess", flags).SetValue(stream, sensor);
        type.GetField("taskDemo", flags).SetValue(stream, demo);
        type.GetField("taskTelemetry", flags).SetValue(stream, reporter);
        type.GetField("boundWorld", flags).SetValue(stream, reporter.WorldId);
        double now = System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;
        var health = (TrackingSampleHealth)typeof(PoseTelemetryReporter).GetField("health", flags).GetValue(reporter);
        Require(health.Observe(new TimestampedTrackingPose {
            pose = Pose.identity, poseTimeSeconds = now, queryTimeSeconds = now, poseFrameId = "unity_center_eye",
            timeSource = "editor", timeSemantics = "query_time_only" }, true, "unity_center_eye", now),
            "test camera world is not ready");
        SetProperty(sensor, "Timestamp", DateTime.UtcNow);

        // The SDK supplies a world pose which already includes this nonidentity tracking transform.
        var sdkWorldPose = new Pose(space.TransformPoint(new Vector3(.02f, 1.15f, .11f)),
            space.rotation * Quaternion.Euler(12, -7, 6));
        var frame = type.GetMethod("MakeFrameSendMeta", flags).Invoke(stream, new object[] {800, 600, sdkWorldPose});
        var context = frame.GetType().GetField("context").GetValue(frame);
        Require(context != null && JsonUtility.ToJson(context).Contains("\"camera_pose_space\":\"unity_world\""),
            "qualified QCAM must declare the coordinate space of its exposure pose");
        var bytes = (byte[])type.GetMethod("BuildHeader", flags).Invoke(stream, new[] {(object)20, 0, frame});
        var position = new Vector3(BitConverter.ToSingle(bytes, 64), BitConverter.ToSingle(bytes, 68), BitConverter.ToSingle(bytes, 72));
        var rotation = new Quaternion(BitConverter.ToSingle(bytes, 76), BitConverter.ToSingle(bytes, 80),
            BitConverter.ToSingle(bytes, 84), BitConverter.ToSingle(bytes, 88));
        Require(Vector3.Distance(position, sdkWorldPose.position) < 1e-6f && Quaternion.Angle(rotation, sdkWorldPose.rotation) < .01f,
            "QCAM header applied the rig offset to an already world-locked exposure");
        Debug.Log("PASS: QCAM preserves SDK world position and rotation under a translated and rotated MRUK tracking space.");
    }

    private static void CheckPixels(Scene scene, Transform owner, ColorSortPanel panel, ColorSortClient client,
        QuestTrackMarker marker, PoseTelemetryReporter reporter)
    {
        Require(SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null, "pixel check requires a graphics device");
        const int width = 720, height = 480, layer = 28;
        var eye = new GameObject("Monoscopic inspection camera");
        eye.transform.SetParent(owner, false);
        var cam = eye.AddComponent<Camera>();
        cam.enabled = true;
        cam.cameraType = CameraType.Preview;
        cam.scene = scene;
        cam.overrideSceneCullingMask = EditorSceneManager.GetSceneCullingMask(scene);
        cam.stereoTargetEye = StereoTargetEyeMask.None;
        cam.cullingMask = 1 << layer;
        cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = Color.black;
        cam.allowHDR = false; cam.allowMSAA = false; cam.useOcclusionCulling = false;
        cam.nearClipPlane = .05f; cam.farClipPlane = 3f; cam.fieldOfView = 52;
        cam.aspect = (float)width / height;
        reporter.trackingFrame = eye.transform;
        foreach (var child in marker.GetComponentsInChildren<Transform>(true)) child.gameObject.layer = layer;
        var target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32);
        var readback = new Texture2D(width, height, TextureFormat.RGBA32, false);
        var previous = RenderTexture.active;
        var shader = Shader.Find(GraphicsSettings.currentRenderPipeline != null ? "Universal Render Pipeline/Unlit" : "Unlit/Color");
        Require(shader && shader.isSupported, "opaque occluder test shader unavailable");
        var boardMaterial = new Material(shader);
        var probeMaterial = new Material(shader);
        try
        {
            Require(target.Create(), "cannot allocate test render target");
            cam.targetTexture = target;
            GameObject Box(string name, Vector3 position, Vector3 scale, Material material, Color color)
            {
                var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
                box.name = name;
                box.transform.SetParent(owner, false);
                box.transform.localPosition = position; box.transform.localScale = scale;
                box.layer = layer;
                material.SetColor(material.HasProperty("_BaseColor") ? "_BaseColor" : "_Color", color);
                box.GetComponent<Renderer>().sharedMaterial = material;
                return box;
            }
            var board = Box("Opaque blue foreground at 0.35 m", new Vector3(0, 0, .35f), new Vector3(.8f, .6f, .015f), boardMaterial, Color.blue);
            Box("Ordinary green depth probe behind foreground", new Vector3(0, 0, .64f), Vector3.one * .07f, probeMaterial, Color.green);
            Color32[] Pixels()
            {
                if (GraphicsSettings.currentRenderPipeline == null) cam.Render();
                else RenderPipeline.SubmitRenderRequest(cam, new RenderPipeline.StandardRequest { destination = target });
                RenderTexture.active = target;
                readback.ReadPixels(new Rect(0, 0, width, height), 0, 0);
                readback.Apply();
                return readback.GetPixels32();
            }
            int Area(Color32[] pixels, Vector3 point, float halfWidth, float below, float above, Func<Color32,bool> match)
            {
                var lo = cam.WorldToViewportPoint(point + new Vector3(-halfWidth, -below, 0));
                var hi = cam.WorldToViewportPoint(point + new Vector3(halfWidth, above, 0));
                int sum = 0;
                for (int y = Mathf.Clamp(Mathf.FloorToInt(lo.y * height), 0, height); y < Mathf.Clamp(Mathf.CeilToInt(hi.y * height), 0, height); y++)
                    for (int x = Mathf.Clamp(Mathf.FloorToInt(lo.x * width), 0, width); x < Mathf.Clamp(Mathf.CeilToInt(hi.x * width), 0, width); x++)
                        if (match(pixels[y * width + x])) sum++;
                return sum;
            }
            bool Gold(Color32 c) => c.r > 130 && c.g > 105 && c.b + 32 < c.g && c.b + 45 < c.r;
            bool Green(Color32 c) => c.g > 100 && c.g > c.r + 50 && c.g > c.b + 50;
            bool Blue(Color32 c) => c.b > 100 && c.b > c.r + 50 && c.b > c.g + 50;
            var probe = new Vector3(0, 0, .64f);
            board.SetActive(false);
            marker.Hide();
            Require(Area(Pixels(), probe, .04f, .04f, .04f, Green) > 100, "opaque depth probe never rendered");
            board.SetActive(true);
            var baseline = Pixels();
            Require(Area(baseline, probe, .04f, .04f, .04f, Green) == 0 &&
                    Area(baseline, probe, .04f, .04f, .04f, Blue) > 100, "foreground failed to occlude ordinary geometry");

            // Use the PC's wire layout and clock magnitude, including the rounded scene time
            // and the unrounded per-track last_seen sent for the same exposure.
            var receive = typeof(ColorSortClient).GetMethod("Receive", BindingFlags.NonPublic | BindingFlags.Instance);
            int revision = 0;
            void Send(Vector3 unityPoint, double age = .08, string world = null)
            {
                var source = new ColorSortSnapshot {
                    protocol_version = 1, type = "color_sort_snapshot", color_sort_session_id = "quest-pixel-test",
                    revision = ++revision, frame_id = "headset_local_world", observed_at_s = 5736272.360637 + revision,
                    observation_method = "quest_rgb_known_size", scene_age_s = .08, scene_fresh = true,
                    world_context = new ColorSortWorldContext { mode = "headset_local", frame_id = "headset_local_world",
                        device_id = reporter.DeviceId, local_world_id = world ?? reporter.WorldId,
                        sensor_world_revision = QuestCameraBinaryTcpStreamer.SensorWorldRevision, tracking_valid = true,
                        units = "m", coordinate_convention = "right_handed_y_up" },
                    tracks = new[] {new ColorSortTrack { object_id = "cube-000025", color = "red", status = "available",
                        quality = .52f, observation_age_s = age, last_seen = 5736272.360637069 + revision,
                        position = new[] {unityPoint.x, unityPoint.y, -unityPoint.z} }},
                    operations = new ColorSortOperation[0], progress = new ColorSortCounts(), goal = new ColorSortCounts(),
                    fusion_audit = new ColorSortFusionAudit { scene_max_age_s = .75, consumed_cohorts = revision }
                };
                receive.Invoke(client, new object[] { JsonUtility.ToJson(source) });
                Require(Math.Abs(client.Snapshot.observed_at_s - source.observed_at_s) < .000002 &&
                    Math.Abs(client.Snapshot.tracks[0].last_seen - source.tracks[0].last_seen) < .000002,
                    "wire parser lost timestamp precision at the real PC clock magnitude");
                panel.Refresh();
                if (panel.SelectedTrackId == null)
                    typeof(ColorSortPanel).GetMethod("Activate", BindingFlags.Instance | BindingFlags.NonPublic).Invoke(panel, new object[] { "track" });
                marker.Refresh(panel, true, true, null, reporter);
            }
            var left = new Vector3(-.17f, -.04f, .72f);
            var right = new Vector3(.17f, -.04f, .72f);
            int GoldAt(Color32[] pixels, Vector3 pos) => Area(pixels, pos, .06f, .045f, .105f, Gold);
            Require(GoldAt(baseline, left) == 0 && GoldAt(baseline, right) == 0, "ambiguous target colours in baseline");
            Send(left);
            Require(marker.gameObject.activeSelf && marker.Status == "in view", "left marker: " + marker.Status);
            var onLeft = Pixels();
            int leftCount = GoldAt(onLeft, left);
            Require(leftCount >= 16 && GoldAt(onLeft, right) == 0, "left target missing or duplicated through occluder: " + leftCount);
            Send(right);
            Require(marker.gameObject.activeSelf && marker.Status == "in view", "right marker: " + marker.Status);
            var onRight = Pixels();
            int rightCount = GoldAt(onRight, right);
            Require(rightCount >= 16 && GoldAt(onRight, left) == 0, "marker failed to follow right target through occluder: " + rightCount);
            Send(right, age: 1.0);
            Require(!marker.gameObject.activeSelf && marker.Status == "track expired" && GoldAt(Pixels(), right) == 0,
                "expired selected track still has pixels or incorrect status: " + marker.Status);
            Send(right, world: "other");
            Require(!marker.gameObject.activeSelf && marker.Status == "wrong headset world", "foreign world: " + marker.Status);
            Send(new Vector3(2, 0, .7f));
            Require(marker.Status == "out of view", "lateral target: " + marker.Status);
            Send(new Vector3(0, 0, -.7f));
            Require(marker.Status == "behind headset", "rear target: " + marker.Status);
            Debug.Log($"Quest marker pixel coverage through opaque foreground: left={leftCount}, right={rightCount}");
        }
        finally
        {
            cam.targetTexture = null;
            RenderTexture.active = previous;
            UnityEngine.Object.DestroyImmediate(readback);
            target.Release();
            UnityEngine.Object.DestroyImmediate(target);
            UnityEngine.Object.DestroyImmediate(boardMaterial);
            UnityEngine.Object.DestroyImmediate(probeMaterial);
        }
    }

    public static void RunBatch() => FinishBatch(false);
    public static void RunGraphicsBatch() => FinishBatch(true);

    private static void FinishBatch(bool renderPixels)
    {
        try { Debug.Log(Run(renderPixels)); EditorApplication.Exit(0); }
        catch (Exception ex) { Debug.LogException(ex); EditorApplication.Exit(1); }
    }
}
