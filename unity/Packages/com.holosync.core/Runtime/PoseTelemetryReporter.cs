using System;
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.XR;

namespace HoloSync
{
    /// <summary>
    /// Streams the current Unity head pose and NTP-style clock samples to the desktop OTS collector.
    /// This records app-local coordinates; each app launch receives a fresh local_world_id.
    /// </summary>
    public sealed class PoseTelemetryReporter : MonoBehaviour
    {
        public string collectorHost = "pc.example.invalid";
        public int collectorPort = 42123;
        public float sampleRateHz = 30f;
        public float clockSyncIntervalSeconds = 1f;
        public Transform trackingFrame;
        public MonoBehaviour timestampedTrackingProvider;
        public MonoBehaviour sensorWorldContextProvider;
        public string expectedPoseFrameId = "unity_center_eye";

        public string DeviceId { get; private set; }
        public string SessionId { get; private set; }
        public string WorldId { get; private set; }
        public event Action<string> LocalWorldChanged;
        public string LastWorldChangeReason { get; private set; } = "Not started";
        public bool TrackingOriginUnreliable { get; private set; } = true;
        public bool TrackingReady { get { health.Refresh(LocalSeconds); return health.IsReady; } }
        public string TrackingDetail { get { health.Refresh(LocalSeconds); return health.Detail; } }
        public long TrackingRevision { get { health.Refresh(LocalSeconds); return health.Revision; } }
        public double LastClockQuantizationSeconds { get; private set; }

        [Serializable] private sealed class PosePacket
        {
            public int protocol_version = 1;
            public string type = "pose", device_id, session_id, world_id;
            public double local_time;
            public string sample_time_source = "unity_update_query";
            public string pose_frame_id = "unity_center_eye", pose_time_semantics = "query_time_only";
            public double query_time;
            public long sequence;
            public float[] position_unity, rotation_unity_xyzw;
            public bool tracking_valid;
            public string sensor_world_id;
            public long sensor_world_revision;
            public bool sensor_world_ready;
            public double sensor_world_bound_time;
        }

        [Serializable] private sealed class SyncRequest
        {
            public int protocol_version = 1;
            public string type = "sync_request", request_id, device_id, session_id, world_id;
            public double device_send;
        }

        [Serializable] private sealed class SyncReply
        {
            public string type, request_id;
            public double device_send, host_receive, host_send;
        }

        [Serializable] private sealed class SyncResult
        {
            public int protocol_version = 1;
            public string type = "sync_result", device_id, session_id, world_id, request_id;
            public double device_send, host_receive, host_send, device_receive;
            // Optional audit fields. The four fitted timestamps retain their
            // existing meanings; device_send is the exact original wire value.
            public string device_send_sampled_roundtrip;
            public double device_send_quantization_seconds;
        }

        private UdpClient socket;
        private IPEndPoint destination;
        private Thread receiveThread;
        private volatile bool running;
        private bool initialized;
        private long nextPoseTicks, nextSyncTicks;
        private long poseSequence;
        private bool hasTrackedPose, trackingInterrupted;
        private bool applicationPaused;
        private readonly TrackingSampleHealth health = new TrackingSampleHealth();
        private readonly TelemetryClockRequests clockRequests = new TelemetryClockRequests();
        private XRInputSubsystem[] inputSubsystems;
        private static readonly double StopwatchFrequency = Stopwatch.Frequency;
        private static double LocalSeconds => Stopwatch.GetTimestamp() / StopwatchFrequency;

        public void Configure(string deviceId, Transform headTrackingFrame, string host, int port)
        {
            if (initialized) StopSocket();
            initialized = false;
            health.Invalidate("Tracking configuration changed", true);
            TrackingOriginUnreliable = true;
            DeviceId = deviceId;
            hasTrackedPose = trackingInterrupted = false;
            poseSequence = nextPoseTicks = nextSyncTicks = 0;
            trackingFrame = headTrackingFrame;
            collectorHost = host;
            collectorPort = port;
            RefreshTrackingOriginSubscriptions();
            EnsureStarted();
        }

        private void OnEnable()
        {
            RefreshTrackingOriginSubscriptions();
            if (!string.IsNullOrEmpty(DeviceId))
            {
                initialized = false;
                EnsureStarted();
            }
        }

        private void RefreshTrackingOriginSubscriptions()
        {
            if (inputSubsystems != null)
                foreach (var subsystem in inputSubsystems)
                    if (subsystem != null) subsystem.trackingOriginUpdated -= OnTrackingOriginUpdated;
            var systems = new System.Collections.Generic.List<XRInputSubsystem>();
            SubsystemManager.GetSubsystems(systems);
            inputSubsystems = systems.ToArray();
            foreach (var subsystem in inputSubsystems)
                if (subsystem != null) subsystem.trackingOriginUpdated += OnTrackingOriginUpdated;
        }

        private void OnDisable()
        {
            if (inputSubsystems != null)
                foreach (var subsystem in inputSubsystems)
                    if (subsystem != null) subsystem.trackingOriginUpdated -= OnTrackingOriginUpdated;
            inputSubsystems = null;
            StopSocket();
            initialized = false;
            health.Invalidate("Tracking component disabled", true);
            TrackingOriginUnreliable = true;
        }

        private void OnDestroy() => StopSocket();

        private void OnApplicationPause(bool paused)
        {
            applicationPaused = paused;
            if (paused)
            {
                health.Invalidate("Application paused", true);
                TrackingOriginUnreliable = true;
                clockRequests.Clear();
            }
            if (!paused && initialized)
                BeginNewWorld("app resumed; tracking origin may have changed");
        }

        private void OnTrackingOriginUpdated(XRInputSubsystem subsystem)
        {
            if (initialized) BeginNewWorld("XR tracking origin updated");
        }

        public void NotifyTrackingOriginChanged(string reason)
        {
            if (initialized) BeginNewWorld(reason);
        }

        private void EnsureStarted()
        {
            if (initialized || !isActiveAndEnabled) return;
            if (string.IsNullOrWhiteSpace(DeviceId)) DeviceId = "device-" + Guid.NewGuid().ToString("N").Substring(0, 12);
            if (trackingFrame == null && Camera.main != null) trackingFrame = Camera.main.transform;
            SessionId = Guid.NewGuid().ToString("N");
            BeginNewWorld("application session started");
            if (string.IsNullOrWhiteSpace(collectorHost) || collectorPort < 1 || collectorPort > 65535)
            {
                UnityEngine.Debug.LogWarning("[HoloSync telemetry] Collector endpoint is invalid; pose capture is disabled.");
                initialized = true;
                return;
            }
            try
            {
                destination = new IPEndPoint(IPAddress.Parse(collectorHost), collectorPort);
                socket = new UdpClient(0);
                running = true;
                receiveThread = new Thread(ReceiveLoop) { IsBackground = true, Name = "HoloSyncPoseClockSync" };
                receiveThread.Start();
                initialized = true;
            }
            catch (Exception ex)
            {
                UnityEngine.Debug.LogWarning("[HoloSync telemetry] Could not open UDP telemetry socket: " + ex.Message);
                StopSocket();
                initialized = true;
            }
        }

        private void BeginNewWorld(string reason)
        {
            WorldId = Guid.NewGuid().ToString("N");
            LastWorldChangeReason = reason;
            health.Invalidate("Local world changed: " + reason, true);
            TrackingOriginUnreliable = true;
            trackingInterrupted = false;
            clockRequests.Clear();
            UnityEngine.Debug.Log("[HoloSync telemetry] New local_world_id " + WorldId + " (" + reason + ")");
            LocalWorldChanged?.Invoke(WorldId);
        }

        private void LateUpdate()
        {
            // Tracking health is a local application gate, independent of UDP
            // collector configuration or reachability.
            if (!initialized || applicationPaused) return;
            long nowTicks = Stopwatch.GetTimestamp();
            if (nowTicks >= nextPoseTicks)
            {
                float rate = Mathf.Clamp(sampleRateHz, 1f, 120f);
                nextPoseTicks = nowTicks + (long)(StopwatchFrequency / rate);
                TimestampedTrackingPose sample;
                bool tracked;
                if (timestampedTrackingProvider is ITimestampedTrackingProvider provider)
                {
                    try { tracked = provider.TryGetTimestampedPose(out sample); }
                    catch
                    {
                        // An adapter exception cannot leave the previous sample
                        // eligible until the next successful native query.
                        sample = new TimestampedTrackingPose { pose = Pose.identity };
                        tracked = false;
                    }
                }
                else
                {
                    InputDevices.GetDeviceAtXRNode(XRNode.Head).TryGetFeatureValue(CommonUsages.isTracked, out tracked);
                    tracked = tracked && trackingFrame != null;
                    sample = new TimestampedTrackingPose {
                        pose = trackingFrame != null ? new Pose(trackingFrame.position, trackingFrame.rotation) : Pose.identity,
                        poseTimeSeconds = nowTicks / StopwatchFrequency,
                        queryTimeSeconds = nowTicks / StopwatchFrequency,
                        poseFrameId = "unity_center_eye", timeSource = "unity_late_update_query",
                        timeSemantics = "query_time_only"
                    };
                    sample.trackingOriginUnreliable = !tracked;
                }
                if (tracked && !sample.trackingOriginUnreliable && trackingInterrupted)
                {
                    BeginNewWorld("Tracking recovered; local world requires new registration");
                    trackingInterrupted = false;
                }
                TrackingOriginUnreliable = sample.trackingOriginUnreliable;
                bool sampleReady = health.Observe(sample, tracked, expectedPoseFrameId, LocalSeconds);
                if (sampleReady) hasTrackedPose = true;
                else if (hasTrackedPose && sample.trackingOriginUnreliable) trackingInterrupted = true;
                // Invalid observations never reuse a last-good pose. Keep the
                // JSON transport finite even when an adapter returned NaN.
                Pose packetPose = sampleReady ? sample.pose : Pose.identity;
                double packetNow = LocalSeconds;
                var packet = new PosePacket
                {
                    device_id = DeviceId, session_id = SessionId, world_id = WorldId,
                    local_time = TrackingSampleHealth.Finite(sample.poseTimeSeconds) ? sample.poseTimeSeconds : packetNow,
                    query_time = TrackingSampleHealth.Finite(sample.queryTimeSeconds) ? sample.queryTimeSeconds : packetNow,
                    pose_frame_id = sample.poseFrameId, sample_time_source = sample.timeSource,
                    pose_time_semantics = sample.timeSemantics, sequence = ++poseSequence,
                    position_unity = new[] { packetPose.position.x, packetPose.position.y, packetPose.position.z },
                    rotation_unity_xyzw = new[] { packetPose.rotation.x, packetPose.rotation.y,
                                                  packetPose.rotation.z, packetPose.rotation.w },
                    tracking_valid = sampleReady
                };
                if (sensorWorldContextProvider is ISensorWorldContextProvider sensorProvider)
                {
                    try
                    {
                        var binding = sensorProvider.SensorWorld;
                        packet.sensor_world_id = binding.worldId;
                        packet.sensor_world_revision = binding.revision;
                        packet.sensor_world_bound_time = TrackingSampleHealth.Finite(binding.boundDeviceTimeSeconds)
                            ? binding.boundDeviceTimeSeconds : 0;
                        packet.sensor_world_ready = sampleReady && binding.ready && binding.worldId == WorldId &&
                            binding.revision > 0 && packet.sensor_world_bound_time > 0 && packet.sensor_world_bound_time <= packetNow;
                    }
                    catch { packet.sensor_world_ready = false; }
                }
                if (socket != null) Send(JsonUtility.ToJson(packet));
            }
            if (socket != null && nowTicks >= nextSyncTicks)
            {
                nextSyncTicks = nowTicks + (long)(StopwatchFrequency * Mathf.Max(.2f, clockSyncIntervalSeconds));
                try
                {
                    double sampled = LocalSeconds;
                    double canonical = TelemetryClockSerialization.Canonicalize(sampled, out double quantization);
                    var request = new SyncRequest { request_id = Guid.NewGuid().ToString("N"), device_id = DeviceId,
                        session_id = SessionId, world_id = WorldId, device_send = canonical };
                    string json = JsonUtility.ToJson(request);
                    // Check the actual request envelope, not just the helper's
                    // stamp DTO, before recording what the collector will echo.
                    if (JsonUtility.FromJson<SyncRequest>(json).device_send != canonical)
                        throw new FormatException("Clock request envelope changed the canonical timestamp");
                    LastClockQuantizationSeconds = quantization;
                    clockRequests.Add(request.request_id, request.device_id, request.session_id, request.world_id,
                        canonical, sampled);
                    Send(json);
                }
                catch (Exception error)
                {
                    UnityEngine.Debug.LogWarning("[HoloSync telemetry] Clock request was not sent: " + error.Message);
                }
            }
        }

        private void ReceiveLoop()
        {
            while (running && socket != null)
            {
                try
                {
                    IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
                    byte[] data = socket.Receive(ref remote);
                    double receiveTime = LocalSeconds;
                    if (destination == null || !remote.Address.Equals(destination.Address) || remote.Port != destination.Port)
                        continue;
                    string json = Encoding.UTF8.GetString(data);
                    var reply = JsonUtility.FromJson<SyncReply>(json);
                    if (reply == null || reply.type != "sync_reply") continue;
                    if (!clockRequests.TryConsume(reply.request_id, reply.device_send, reply.host_receive, reply.host_send,
                        receiveTime, DeviceId, SessionId, WorldId, out var request)) continue;
                    var result = new SyncResult { request_id = reply.request_id, device_id = request.DeviceId,
                        session_id = request.SessionId, world_id = request.WorldId, device_send = request.DeviceSend,
                        host_receive = reply.host_receive, host_send = reply.host_send, device_receive = receiveTime,
                        device_send_sampled_roundtrip = request.SampledDeviceSend.ToString("R", CultureInfo.InvariantCulture),
                        device_send_quantization_seconds = request.QuantizationSeconds };
                    Send(JsonUtility.ToJson(result));
                }
                catch (ObjectDisposedException) { break; }
                catch (SocketException) { if (!running) break; }
                catch { if (!running) break; }
            }
        }

        private void Send(string json)
        {
            try
            {
                byte[] bytes = Encoding.UTF8.GetBytes(json);
                socket.Send(bytes, bytes.Length, destination);
            }
            catch { /* Telemetry is best-effort; capture loss is visible in the host logs. */ }
        }

        private void StopSocket()
        {
            clockRequests.Clear();
            running = false;
            try { socket?.Close(); } catch { }
            socket = null;
            if (receiveThread != null && receiveThread.IsAlive) receiveThread.Join(100);
            receiveThread = null;
        }
    }
}
