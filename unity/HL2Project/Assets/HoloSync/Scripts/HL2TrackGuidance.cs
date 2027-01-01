using System;
using System.IO;
using HoloSync;
using UnityEngine;

namespace HoloSync.HL2
{
    /// <summary>Read-only selected-track overlay; never feeds a pose or verdict to the backend.</summary>
    public sealed class HL2TrackGuidance : MonoBehaviour
    {
        public const string BridgeFileName = "workcell_to_ots.json";
        public string Status { get; private set; } = "AR: alignment required";
        public HL2TrackMarker Marker { get; private set; }
        private ColorSortPanel panel;
        private FileRegistrationProvider registration;
        private PoseTelemetryReporter telemetry;
        private HL2SensorService sensors;
        private WorkcellBridgeDocument bridge;
        private string loadedText, fileError = "workcell alignment required", lastHint;
        private float nextFileCheck;
        private static double Now => (DateTime.UtcNow - new DateTime(1970, 1, 1)).TotalSeconds;

        public void Initialize(ColorSortPanel taskPanel, FileRegistrationProvider provider, Transform head)
        {
            DestroyMarker();
            panel = taskPanel; registration = provider;
            lastHint = null; nextFileCheck = 0;
            Marker = HL2TrackMarker.Create(head);
            ReadFile();
        }
        // These describe this headset, independently of the reference selected by PC.
        public void ConfigureHeadsetContext(PoseTelemetryReporter reporter, HL2SensorService service)
        { telemetry = reporter; sensors = service; }

        private void ReadFile()
        {
            string path = Path.Combine(Application.persistentDataPath, BridgeFileName);
            try
            {
                if (!File.Exists(path)) { bridge = null; loadedText = null; fileError = "workcell alignment required"; return; }
                string text = File.ReadAllText(path);
                if (text == loadedText) return;
                bridge = null; loadedText = null;
                bridge = JsonUtility.FromJson<WorkcellBridgeDocument>(text);
                if (bridge == null) throw new FormatException("empty workcell alignment");
                loadedText = text; fileError = null;
            }
            catch (Exception) { bridge = null; loadedText = null; fileError = "workcell alignment file invalid"; }
        }

        // Called after the demo's same-frame tracking and registration checks.
        public void Refresh(bool taskVisible, bool trackingReady)
        {
            if (Marker == null || panel == null) return;
            if (!isActiveAndEnabled) { Marker.Hide(); return; }
            if (Time.unscaledTime >= nextFileCheck) { nextFileCheck = Time.unscaledTime + 1f; ReadFile(); }
            string why = Evaluate(taskVisible, trackingReady, Time.realtimeSinceStartupAsDouble, Now, out Pose pose, out ColorSortTrack track);
            if (why != null) { Marker.Hide(); Status = "AR: " + why; }
            else
            {
                Marker.Show(pose.position, pose.rotation, track.object_id, track.color, track.status);
                Status = "AR: selected center (not bounds)";
            }
            if (lastHint != Status)
            {
                lastHint = Status;
                panel.SetInteractionHint(Status + " | LEFT fist: full / summary");
            }
        }

        private string Evaluate(bool taskVisible, bool trackingReady, double localNow, double utcNow, out Pose pose, out ColorSortTrack track)
        {
            pose = Pose.identity; track = null;
            if (!taskVisible) return "open task panel";
            var client = panel.Client;
            if (client == null || !client.Connected) return "connect backend";
            if (!client.Synchronized || !client.Fresh) return "waiting for fresh observations";
            if (client.Snapshot.frame_id != "workcell_z_up" && client.Snapshot.frame_id != "headset_local_world") return "unsupported task frame";
            if (panel.SelectedTrackId == null) return "Next track selects a center";
            track = panel.SelectedTrack;
            if (track == null) return "track lost; select again";
            if (!WorkcellBridgeDocument.ValidPoint(track.position) || !WorkcellBridgeDocument.Finite(track.quality) || track.quality <= 0 || track.quality > 1)
                return "track data invalid";
            // State.Age retains elapsed age across duplicate captures. Merely
            // receiving the same old packet again must not renew this marker.
            double elapsed = Math.Max(Math.Max(0, localNow - client.State.ReceivedAt),
                client.State.Age(localNow) - client.Snapshot.scene_age_s);
            double age = track.observation_age_s + elapsed;
            double limit = client.Snapshot.fusion_audit.scene_max_age_s;
            if (!WorkcellBridgeDocument.Finite(track.observation_age_s) || track.observation_age_s < 0 || !WorkcellBridgeDocument.Finite(age) || age > limit)
                return "selected track stale";
            if (!trackingReady) return "headset tracking unavailable";
            var context = client.Snapshot.world_context;
            if (client.Snapshot.frame_id == "headset_local_world")
            {
                if (context == null || context.mode != "headset_local" || context.frame_id != "headset_local_world" ||
                    context.units != "m" || context.coordinate_convention != "right_handed_y_up" || !context.tracking_valid)
                    return "local-world context invalid";
                if (telemetry == null || context.device_id != telemetry.DeviceId || context.local_world_id != telemetry.WorldId)
                    return "local world belongs to another device/session";
                var binding = sensors != null ? sensors.SensorWorld : default;
                double deviceNow = (double)System.Diagnostics.Stopwatch.GetTimestamp() / System.Diagnostics.Stopwatch.Frequency;
                if (!binding.ready || binding.worldId != telemetry.WorldId || binding.revision <= 0 ||
                    context.sensor_world_revision != binding.revision || !WorkcellBridgeDocument.Finite(binding.boundDeviceTimeSeconds) ||
                    binding.boundDeviceTimeSeconds <= 0 || binding.boundDeviceTimeSeconds > deviceNow)
                    return "sensor world binding unavailable";
                pose = new Pose(SpatialConversion.ProtocolPosition(new Vector3(track.position[0], track.position[1], track.position[2])), Quaternion.identity);
                return null;
            }
            if (context != null)
            {
                if (context.mode != "ots" || context.frame_id != "ots_world" || context.units != "m" ||
                    context.coordinate_convention != "right_handed_y_up")
                    return "backend world context invalid";
                // An explicit PC context is authoritative. A device-side legacy
                // bridge must never override an unavailable or rejected PC transform.
                if (!context.transform_available) return "backend workcell alignment required";
                if (string.IsNullOrWhiteSpace(context.calibration_id) || !WorkcellBridgeDocument.ValidPoint(track.world_position))
                    return "OTS world position invalid";
                if (registration == null || registration.Status != RegistrationStatus.Valid) return "headset registration required";
                var localFromOts = SpatialConversion.Inverse(registration.GlobalFromLocal);
                pose = new Pose(localFromOts.position + localFromOts.rotation * SpatialConversion.ProtocolPosition(
                    new Vector3(track.world_position[0], track.world_position[1], track.world_position[2])), localFromOts.rotation);
                return null;
            }
            // Compatibility for old workcell snapshots with no world_context at all.
            if (registration == null || registration.Status != RegistrationStatus.Valid) return "headset registration required";
            if (bridge == null) return fileError ?? "workcell alignment required";
            try { pose = WorkcellBridgeDocument.Locate(registration.GlobalFromLocal, bridge.Validate(client.Snapshot.color_sort_session_id, utcNow), track.position); }
            catch (FormatException ex) { return ex.Message; }
            return null;
        }
        private void OnDisable() { if (Marker != null) Marker.Hide(); }
        private void OnApplicationPause(bool paused) { if (paused && Marker != null) Marker.Hide(); }
        private void DestroyMarker()
        {
            if (Marker != null)
            {
                Marker.Hide();
                if (Application.isPlaying) Destroy(Marker.gameObject); else DestroyImmediate(Marker.gameObject);
                Marker = null;
            }
        }
        private void OnDestroy() => DestroyMarker();
    }
}
