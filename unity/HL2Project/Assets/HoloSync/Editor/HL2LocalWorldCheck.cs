using System;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace HoloSync.HL2.Editor
{
    /// <summary>Injected sensor/local-world fixtures and localhost UDP only; no native sensors or package build.</summary>
    public static class HL2LocalWorldCheck
    {
        private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
        private static int assertions;
        private static double DeviceNow => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;
        private static void Require(bool condition, string reason)
        { assertions++; if (!condition) throw new Exception(reason); }
        private static void Close(Vector3 actual, Vector3 expected, string reason)
        { Require(Vector3.Distance(actual, expected) < .00002f, reason + ": " + actual + " expected " + expected); }
        private static void Set(object target, string name, object value)
        {
            var field = target.GetType().GetField(name, Private);
            if (field != null) { field.SetValue(target, value); return; }
            var property = target.GetType().GetProperty(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (property == null || property.GetSetMethod(true) == null) throw new MissingMemberException(target.GetType().Name, name);
            property.GetSetMethod(true).Invoke(target, new[] { value });
        }
        private static object Call(object target, string name, params object[] args)
        {
            try { return target.GetType().GetMethod(name, Private).Invoke(target, args); }
            catch (TargetInvocationException ex) { throw ex.InnerException ?? ex; }
        }
        private static Transform Child(string name, Transform parent)
        { var child = new GameObject(name); child.transform.SetParent(parent, false); return child.transform; }
        private static SensorWorldBinding Binding(string world = "local-world-a", long revision = 7, bool ready = true) =>
            new SensorWorldBinding { worldId = world, revision = revision, ready = ready, boundDeviceTimeSeconds = DeviceNow - 1 };
        private static ColorSortSnapshot Snapshot(int revision, string session = "local-task", double age = .01) => new ColorSortSnapshot {
            protocol_version = 1, type = "color_sort_snapshot", color_sort_session_id = session, frame_id = "headset_local_world",
            revision = revision, observed_at_s = 1000 + revision, scene_age_s = age, scene_fresh = age < .75,
            task_mode = "perception_only", placement_configured = false, complete = true,
            world_context = new ColorSortWorldContext { mode = "headset_local", frame_id = "headset_local_world",
                device_id = "hl2-local-test", local_world_id = "local-world-a", sensor_world_revision = 7,
                units = "m", coordinate_convention = "right_handed_y_up", tracking_valid = true },
            fusion_audit = new ColorSortFusionAudit { scene_max_age_s = .75 },
            goal = new ColorSortCounts { red = 2, green = 3, blue = 4 }, progress = new ColorSortCounts(),
            tracks = new[] { new ColorSortTrack { object_id = "cube-000001", color = "blue", status = "available",
                position = new[] { .2f, .4f, 1.1f }, world_position = new[] { 9f, 9f, 9f }, quality = .9f,
                observation_age_s = .01 } }, operations = new ColorSortOperation[0]
        };
        private static void Receive(ColorSortClient client, ColorSortPanel panel, ColorSortSnapshot snapshot)
        { Call(client, "Receive", JsonUtility.ToJson(snapshot)); panel.Refresh(); }
        // JsonUtility serializes null inline classes as default objects. Old Python
        // servers omit this member, so reproduce that actual wire format explicitly.
        public static string LegacySnapshotJson(ColorSortSnapshot snapshot)
        {
            string json = JsonUtility.ToJson(snapshot);
            string member = "\"world_context\":" + JsonUtility.ToJson(snapshot.world_context ?? new ColorSortWorldContext()) + ",";
            Require(json.Contains(member), "Legacy wire fixture could not locate the exact context member");
            string legacy = json.Replace(member, "");
            Require(!legacy.Contains("\"world_context\""), "Legacy wire fixture retained the context member");
            return legacy;
        }
        private static void NextTrack(ColorSortPanel panel)
        {
            var button = panel.GetComponentsInChildren<BoxCollider>().Single(item => item.name == "Next track");
            Physics.SyncTransforms();
            Require(panel.TryActivate(new Ray(button.transform.position - button.transform.forward, button.transform.forward)),
                "Real Next track ray did not activate selection");
        }
        private static void Hidden(HL2TrackGuidance guide, string reason, bool tracking = true, bool visible = true)
        {
            guide.Refresh(visible, tracking);
            Require(!guide.Marker.Visible, reason + " retained marker: " + guide.Status);
        }

        private static void CheckLegacyConfiguration()
        {
            // Exercise the same field-merge parser as Load without touching the
            // real user's LocalState or StreamingAssets files.
            const string settings = "\"serverUri\":\"ws://127.0.0.1:18765\",\"poseCollectorHost\":\"127.0.0.1\",\"poseCollectorPort\":42124,\"deviceId\":\"old-config-device\",\"enablePV\":false";
            var expected = new HL2Configuration();
            JsonUtility.FromJsonOverwrite("{" + settings + "}", expected);
            foreach (string oldValue in new[] { "\"ots\"", "\"headset_local\"", "\"obsolete-mode\"", "null", "42" })
            {
                var actual = new HL2Configuration();
                JsonUtility.FromJsonOverwrite("{" + settings + ",\"spatialReferenceMode\":" + oldValue + "}", actual);
                DeviceEndpointOverride.Validate(actual.serverUri, actual.poseCollectorHost, actual.poseCollectorPort);
                Require(JsonUtility.ToJson(actual) == JsonUtility.ToJson(expected),
                    "Legacy device mode still changes merged endpoint/sensor configuration: " + oldValue);
                Require(actual.enableSensors && actual.enableResearchMode && actual.enablePoseTelemetry && !actual.enablePV && actual.connectOnStart,
                    "Legacy mode changed sensor/telemetry settings or enabled a disabled sensor");
            }
        }

        private static void CheckLocalAndOts()
        {
            global::HoloSync.Editor.ColorSortBuildSetup.EnsurePanelShaders();
            var scene = EditorSceneManager.NewPreviewScene();
            GameObject root = null;
            try
            {
                root = new GameObject("Local world fixture - no sensors"); root.SetActive(false);
                SceneManager.MoveGameObjectToScene(root, scene);
                var transport = root.AddComponent<SharedSceneClient>(); transport.enabled = false;
                transport.deviceId = "hl2-local-test"; transport.serverUri = "ws://127.0.0.1:1";
                var client = ColorSortClient.Ensure(transport); client.enabled = false;
                var head = Child("Example head", root.transform);
                var panel = ColorSortPanel.Create(Child("Task panel", root.transform), client);
                var registration = root.AddComponent<FileRegistrationProvider>(); registration.enabled = false;
                var reporter = root.AddComponent<PoseTelemetryReporter>(); reporter.enabled = false;
                var sensors = root.AddComponent<HL2SensorService>(); sensors.enabled = false;
                var guide = root.AddComponent<HL2TrackGuidance>(); guide.Initialize(panel, registration, head);
                Set(guide, "nextFileCheck", float.PositiveInfinity); Set(guide, "bridge", null);
                guide.ConfigureHeadsetContext(reporter, sensors);
                root.SetActive(true);
                Set(reporter, "DeviceId", "hl2-local-test"); Set(reporter, "WorldId", "local-world-a");
                Set(sensors, "binding", Binding());
                Set(transport, "IsReady", true); Set(transport, "Status", "Connected");
                int revision = 1;
                var local = Snapshot(revision++);
                Receive(client, panel, local); NextTrack(panel);
                Require(panel.SelectedTrackId == "cube-000001", "Actual panel selected another local handle");
                // The backend context is the only mode selection. No local opt-in
                // or OTS registration is needed for this exact current world.
                guide.Refresh(true, true);
                Require(guide.Marker.Visible, "Backend-selected matching local world did not display without device mode: " + guide.Status);
                Close(guide.Marker.Center, new Vector3(.2f, .4f, -1.1f), "RH local point was not reflected once into Unity");
                Close(guide.Marker.transform.up, Vector3.up, "Local Y-up marker direction changed");
                Require(registration.Status == RegistrationStatus.Unregistered, "Local preview silently registered the OTS transform");

                string progress = ColorSortPanel.ProgressText(local, true);
                Require(progress.Contains("VISIBLE") && progress.Contains("B 1") && progress.Contains("targets unset") && !progress.Contains("COMPLETE"),
                    "Perception-only result falsely reported placement completion");
                Require(ColorSortPanel.ProgressText(local, false).Contains("[OLD]"), "Stale perception count lacks stale label");
                var rows = panel.GetComponentsInChildren<TextMesh>();
                Require(rows.Any(row => row.text.Contains("VISIBLE") && row.text.Contains("targets unset")), "Actual panel did not use perception-only labels");
                Require(!rows.Any(row => row.text.Contains("COMPLETE")), "Actual perception panel displayed COMPLETE");
                Require(rows.Any(row => row.text.Contains(" LOCAL")), "Actual panel hid its local-coordinate meaning");

                Hidden(guide, "Tracking unavailable", tracking: false);
                Hidden(guide, "Folded panel", visible: false);
                Action<Action<ColorSortSnapshot>, string> rejectContext = (mutate, reason) => {
                    var bad = Snapshot(revision++); mutate(bad); Receive(client, panel, bad); Hidden(guide, reason);
                };
                rejectContext(value => value.world_context = null, "Absent world context");
                Call(client, "Receive", LegacySnapshotJson(Snapshot(revision++))); panel.Refresh();
                Require(client.Snapshot.world_context == null, "Missing wire member created a world context");
                Hidden(guide, "Local world with no context member");
                rejectContext(value => value.world_context.mode = "ots", "Incorrect mode for local position");
                rejectContext(value => value.world_context.mode = "unknown-world-mode", "Unknown backend mode");
                rejectContext(value => value.world_context.frame_id = "ots_world", "Incorrect local context frame");
                rejectContext(value => value.world_context.units = "mm", "Local millimeters without conversion");
                rejectContext(value => value.world_context.coordinate_convention = "left_handed_y_up", "Wrong local handedness");
                rejectContext(value => value.world_context.device_id = "another-headset", "Another device's local world");
                rejectContext(value => value.world_context.local_world_id = "old-world", "Previous local world");
                rejectContext(value => value.world_context.sensor_world_revision = 8, "Mismatched sensor-world revision");
                rejectContext(value => value.world_context.tracking_valid = false, "Backend reports invalid tracking");
                rejectContext(value => value.tracks[0].observation_age_s = .8, "Expired individual local track");
                Receive(client, panel, Snapshot(revision++, age: 1)); Hidden(guide, "Expired local scene");
                Receive(client, panel, Snapshot(revision++));
                Set(sensors, "binding", Binding(ready: false)); Hidden(guide, "Native sensor world unbound");
                Set(sensors, "binding", Binding(world: "old-world")); Hidden(guide, "Native sensor world differs from current Unity world");
                Set(sensors, "binding", Binding());
                guide.ConfigureHeadsetContext(reporter, null); Hidden(guide, "Missing sensor context provider");
                guide.ConfigureHeadsetContext(null, sensors); Hidden(guide, "Missing telemetry world identity");
                guide.ConfigureHeadsetContext(reporter, sensors);
                var zero = Snapshot(revision++); zero.world_context.sensor_world_revision = 0;
                Receive(client, panel, zero); Set(sensors, "binding", Binding(revision: 0)); Hidden(guide, "Zero native binding revision");
                Receive(client, panel, Snapshot(revision++));
                var invalidTime = Binding(); invalidTime.boundDeviceTimeSeconds = double.NaN;
                Set(sensors, "binding", invalidTime); Hidden(guide, "Nonfinite native binding time");
                invalidTime = Binding(); invalidTime.boundDeviceTimeSeconds = DeviceNow + 10;
                Set(sensors, "binding", invalidTime); Hidden(guide, "Future native binding time");
                Set(sensors, "binding", Binding());
                Set(reporter, "WorldId", "new-local-world"); Hidden(guide, "Actual headset world reset with old snapshot");
                Require(registration.Status == RegistrationStatus.Unregistered, "World reset installed an identity OTS registration");
                Set(reporter, "WorldId", "local-world-a");
                guide.Refresh(true, true); Require(guide.Marker.Visible, "Local fixture did not recover after explicit matching context");
                transport.Disconnect(); Hidden(guide, "Disconnected local preview");
                Set(transport, "IsReady", true);
                var restarted = Snapshot(1, session: "new-local-task");
                Call(client, "Receive", JsonUtility.ToJson(restarted));
                Require(panel.SelectedTrackId == null, "New task reused same-ID selection before panel refresh");
                panel.Refresh(); Hidden(guide, "New task without a new selection"); NextTrack(panel);
                guide.Refresh(true, true); Require(guide.Marker.Visible, "Explicit new-task selection did not recover");

                // OTS path must use world_position only after genuine registration,
                // even though a Unity identity Pose exists as an unregistered default.
                var ots = Snapshot(2, session: "new-local-task"); ots.frame_id = "workcell_z_up";
                ots.task_mode = "color_sort"; ots.placement_configured = true;
                ots.tracks[0].position = new[] { .01f, .02f, .03f };
                ots.tracks[0].world_position = new[] { 1f, 2f, 3f };
                ots.world_context = new ColorSortWorldContext { mode = "ots", frame_id = "ots_world", units = "m",
                    coordinate_convention = "right_handed_y_up", transform_available = true, calibration_id = "injected-OTS-test" };
                Receive(client, panel, ots); Hidden(guide, "Unregistered OTS is not identity");
                Require(registration.Status == RegistrationStatus.Unregistered, "OTS path changed registration status automatically");
                Set(registration, "GlobalFromLocal", new Pose(new Vector3(.3f, .4f, -.2f), Quaternion.Euler(0, 90, 0)));
                Set(registration, "Status", RegistrationStatus.Valid); guide.Refresh(true, true);
                Require(guide.Marker.Visible, "Explicit OTS world_position and valid registration did not display");
                // R_y(-90) * ((1,2,-3) - (.3,.4,-.2)) = (2.8,1.6,.7).
                Close(guide.Marker.Center, new Vector3(2.8f, 1.6f, .7f), "OTS marker ignored world_position or inverted the wrong transform");
                Require(panel.GetComponentsInChildren<TextMesh>().Any(row => row.text.Contains(" OTS")), "OTS coordinate label missing");

                // A valid legacy device bridge must not override an explicit PC
                // context that is unavailable, unknown, or contradictory.
                var legacyBridge = new WorkcellBridgeDocument { schema_version = 1,
                    source_frame = "workcell_z_up", target_frame = "ots_world", units = "m", source = "calibrated",
                    quality_status = "accepted", calibration_id = "synthetic-legacy-fixture", color_sort_session_id = "new-local-task",
                    expires_unix_seconds = (DateTime.UtcNow - new DateTime(1970, 1, 1)).TotalSeconds + 600,
                    ots_from_workcell = new RegistrationPose { position = new[] { .1f, .2f, .3f }, rotation = new[] { 0f, 0f, 0f, 1f } } };
                Set(guide, "bridge", legacyBridge);
                Action<Action<ColorSortSnapshot>, string> rejectOtsContext = (mutate, reason) => {
                    ots.revision++; ots.observed_at_s++;
                    var bad = JsonUtility.FromJson<ColorSortSnapshot>(JsonUtility.ToJson(ots));
                    mutate(bad); Receive(client, panel, bad); Hidden(guide, reason);
                };
                rejectOtsContext(value => value.world_context.transform_available = false, "PC explicitly lacks workcell alignment despite local bridge");
                rejectOtsContext(value => value.world_context.mode = "unknown-mode", "Unknown PC world must not use old bridge");
                rejectOtsContext(value => value.world_context = new ColorSortWorldContext(), "Explicit empty PC world must not use old bridge");
                rejectOtsContext(value => value.world_context.mode = "headset_local", "PC local mode cannot label workcell positions");
                rejectOtsContext(value => value.world_context.frame_id = "headset_local_world", "OTS context frame mismatch");
                rejectOtsContext(value => value.world_context.units = "mm", "OTS context unit mismatch");
                rejectOtsContext(value => value.world_context.coordinate_convention = "left_handed_y_up", "OTS context handedness mismatch");
                rejectOtsContext(value => value.world_context.calibration_id = "", "Missing PC OTS calibration identity");

                // Compatibility is deliberate only when old servers provide no
                // context at all. This confirms the bridge fixture is usable.
                ots.revision++; ots.observed_at_s++;
                Call(client, "Receive", LegacySnapshotJson(ots)); panel.Refresh();
                Require(client.Snapshot.world_context == null, "Old server's omitted context was not preserved as absent");
                guide.Refresh(true, true);
                Require(guide.Marker.Visible, "Context-free legacy server lost the explicit bridge compatibility path: " + guide.Status);
                ots.revision++; ots.observed_at_s++;
                string annotatedLegacy = LegacySnapshotJson(ots).Insert(1,
                    "\"note\":\"escaped \\\"world_context\\\":{}\",\"nested\":{\"world_context\":{}},");
                Call(client, "Receive", annotatedLegacy); panel.Refresh(); guide.Refresh(true, true);
                Require(client.Snapshot.world_context == null && guide.Marker.Visible,
                    "Nested metadata or quoted text was mistaken for a root world context");
                foreach (string explicitMember in new[] { "\"world_context\":null,", "\"world_context\":{},", "\"world_\\u0063ontext\":{}," })
                {
                    ots.revision++; ots.observed_at_s++;
                    Call(client, "Receive", LegacySnapshotJson(ots).Insert(1, explicitMember)); panel.Refresh();
                    Require(client.Snapshot.world_context != null, "Explicit context member was mistaken for an old server");
                    Hidden(guide, "Explicit null/empty/escaped-key context must not use legacy alignment");
                }
                ots.revision++; ots.observed_at_s++; ots.tracks[0].world_position = null;
                Receive(client, panel, ots); Hidden(guide, "Missing OTS world_position");
                Set(registration, "Status", RegistrationStatus.Invalid);
                ots.revision++; ots.observed_at_s++; ots.tracks[0].world_position = new[] { 1f, 2f, 3f };
                Receive(client, panel, ots); Hidden(guide, "Invalidated OTS registration");
                Require(registration.Status == RegistrationStatus.Invalid, "Guide resurrected invalid OTS registration");

                // Switch back using only a new backend snapshot: the headset
                // remains on the same configuration, even with invalid OTS.
                var backToLocal = Snapshot(checked((int)ots.revision + 1), session: "new-local-task");
                Receive(client, panel, backToLocal); guide.Refresh(true, true);
                Require(guide.Marker.Visible, "Backend local -> OTS -> local switch required a device mode change");
                Close(guide.Marker.Center, new Vector3(.2f, .4f, -1.1f), "Returning local context reused the OTS transform");
                Require(registration.Status == RegistrationStatus.Invalid, "Returning local context changed invalid OTS registration");
            }
            finally
            {
                if (root != null) UnityEngine.Object.DestroyImmediate(root);
                EditorSceneManager.ClosePreviewScene(scene);
            }
        }

        [Serializable] private sealed class PoseWire
        {
            public string type, device_id, world_id, sensor_world_id;
            public long sequence, sensor_world_revision;
            public bool tracking_valid, sensor_world_ready;
            public double local_time, query_time, sensor_world_bound_time;
            public float[] position_unity;
        }

        private static PoseWire ReadPose(UdpClient receiver)
        {
            // The real reporter may send a sync request after the pose. Do not
            // confuse this independent message with serialized sensor evidence.
            for (int attempt = 0; attempt < 4; attempt++)
            {
                IPEndPoint peer = new IPEndPoint(IPAddress.Loopback, 0);
                string raw = Encoding.UTF8.GetString(receiver.Receive(ref peer));
                var packet = JsonUtility.FromJson<PoseWire>(raw);
                if (packet.type != "pose") continue;
                Require(raw.Contains("\"sensor_world_id\"") && raw.Contains("\"sensor_world_ready\"") &&
                        raw.Contains("\"sensor_world_revision\"") && raw.Contains("\"sensor_world_bound_time\""),
                    "Actual UDP pose serialization omitted sensor context fields");
                return packet;
            }
            throw new Exception("No pose packet received from local telemetry fixture");
        }

        private static void CheckTelemetryLoopback()
        {
            GameObject root = null;
            using (var receiver = new UdpClient(new IPEndPoint(IPAddress.Loopback, 0)))
            {
                receiver.Client.ReceiveTimeout = 2000;
                try
                {
                    root = new GameObject("Local telemetry loopback fixture"); root.SetActive(false);
                    var provider = root.AddComponent<HL2LocalWorldTestProvider>();
                    var reporter = root.AddComponent<PoseTelemetryReporter>(); reporter.enabled = false;
                    reporter.timestampedTrackingProvider = provider; reporter.sensorWorldContextProvider = provider;
                    reporter.expectedPoseFrameId = "test_native_frame"; provider.reporter = reporter;
                    root.SetActive(true); reporter.enabled = true;
                    reporter.Configure("hl2-loopback-test", root.transform, "127.0.0.1", ((IPEndPoint)receiver.Client.LocalEndPoint).Port);
                    Action sample = () => { Set(reporter, "nextPoseTicks", 0L); Call(reporter, "LateUpdate"); };
                    sample(); var first = ReadPose(receiver);
                    Require(first.device_id == "hl2-loopback-test" && first.world_id == reporter.WorldId, "Pose UDP identity mismatch");
                    Require(first.tracking_valid && first.sensor_world_ready && first.sensor_world_revision == 7 && first.sensor_world_id == reporter.WorldId,
                        "Valid sensor binding was not present in actual UDP pose");
                    Require(first.sensor_world_bound_time > 0 && first.sensor_world_bound_time <= first.query_time && first.sequence > 0,
                        "UDP binding time / sequence invalid");
                    Close(new Vector3(first.position_unity[0], first.position_unity[1], first.position_unity[2]), new Vector3(.1f, .2f, .3f),
                        "UDP fixture did not serialize actual tracked pose");
                    provider.ready = false; sample(); Require(!ReadPose(receiver).sensor_world_ready, "Unready binding transmitted as ready");
                    provider.ready = true; provider.otherWorld = true; sample(); Require(!ReadPose(receiver).sensor_world_ready, "Wrong sensor world transmitted as ready");
                    provider.otherWorld = false; provider.revision = 0; sample(); Require(!ReadPose(receiver).sensor_world_ready, "Zero sensor revision transmitted as ready");
                    provider.revision = 7; provider.invalidTime = true; sample(); Require(!ReadPose(receiver).sensor_world_ready, "Nonfinite binding time transmitted as ready");
                    provider.invalidTime = false; provider.futureTime = true; sample(); Require(!ReadPose(receiver).sensor_world_ready, "Future binding time transmitted as ready");
                    provider.futureTime = false; provider.tracked = false; sample();
                    var lost = ReadPose(receiver); Require(!lost.tracking_valid && !lost.sensor_world_ready, "Lost tracking retained usable sensor binding");
                    provider.tracked = true; string oldWorld = reporter.WorldId;
                    reporter.NotifyTrackingOriginChanged("synthetic test reset"); sample(); var reset = ReadPose(receiver);
                    Require(reset.world_id != oldWorld && reset.sensor_world_id == reset.world_id && reset.sensor_world_ready,
                        "Local-world reset was not carried into serialized sensor binding");
                    reporter.sensorWorldContextProvider = null; sample();
                    Require(!ReadPose(receiver).sensor_world_ready, "Absent context provider transmitted binding readiness");
                }
                finally { if (root != null) UnityEngine.Object.DestroyImmediate(root); }
            }
        }

        public static string Run()
        {
            assertions = 0;
            CheckLegacyConfiguration(); CheckLocalAndOts(); CheckTelemetryLoopback();
            return "PASS: " + assertions + " assertions. Backend-selected local/OTS/local overlay without device mode; legacy mode configuration ignored; RH point mapping; binding/age/tracking gates; explicit backend context cannot fall back to device bridge; no identity OTS registration; perception-only labels; actual localhost UDP sensor_world serialization. Synthetic providers and local networking only; no HL2 hardware, no package build.";
        }
        public static void RunBatch()
        {
            string output = "Artifacts/HL2LocalWorld";
            string[] args = Environment.GetCommandLineArgs(); int index = Array.IndexOf(args, "-holosyncLocalWorldOutput");
            if (index >= 0 && index + 1 < args.Length) output = args[index + 1];
            Directory.CreateDirectory(output);
            string result;
            try { result = Run(); } catch (Exception ex) { result = "FAIL: " + ex; }
            File.WriteAllText(Path.Combine(output, "local-world-check.txt"), result);
            Debug.Log(result); EditorApplication.Exit(result.StartsWith("PASS", StringComparison.Ordinal) ? 0 : 1);
        }
    }

    /// <summary>Editor-only test double; no native calls or hardware.</summary>
    public sealed class HL2LocalWorldTestProvider : MonoBehaviour, ITimestampedTrackingProvider, ISensorWorldContextProvider
    {
        public PoseTelemetryReporter reporter;
        public bool tracked = true, ready = true, otherWorld, invalidTime, futureTime;
        public long revision = 7;
        private static double Now => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;
        public SensorWorldBinding SensorWorld => new SensorWorldBinding { worldId = otherWorld ? "old-world" : reporter.WorldId,
            revision = revision, ready = ready, boundDeviceTimeSeconds = invalidTime ? double.NaN : futureTime ? Now + 10 : Now - 1 };
        public bool TryGetTimestampedPose(out TimestampedTrackingPose sample)
        {
            double now = Now;
            sample = new TimestampedTrackingPose { pose = new Pose(new Vector3(.1f, .2f, .3f), Quaternion.identity),
                poseTimeSeconds = now - .01, queryTimeSeconds = now, poseFrameId = "test_native_frame",
                timeSource = "editor_synthetic_qpc", timeSemantics = "target_time", trackingOriginUnreliable = false };
            return tracked;
        }
    }
}
