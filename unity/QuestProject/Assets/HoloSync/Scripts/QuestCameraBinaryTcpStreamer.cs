using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Reflection;
using HoloSync;
using Meta.XR;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// HoloSync QCAM v1 sender. An invited frame carries a JSON world context
/// followed by a QCAM header, JPEG image and optional measured DPT2 depth.
/// </summary>
public class QuestCameraBinaryTcpStreamer : MonoBehaviour
{
    public const int SensorWorldRevision = 1; // Each new tracking world gets a unique WorldId.
    private static double DeviceSeconds => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;
    // The installed MRUK exposes the epoch stamp publicly and uses this paired XrTime
    // internally for the exposure-time camera pose. A missing field invalidates depth pairing.
    private static readonly FieldInfo CameraXrTimestamp = typeof(PassthroughCameraAccess).GetField(
        "_timestampNsMonotonic", BindingFlags.Instance | BindingFlags.NonPublic);
    private QuestSharedSpaceDemo taskDemo;
    private PoseTelemetryReporter taskTelemetry;
    private ColorSortClient taskClient;
    private string boundWorld;
    private double boundSince, lastDepthSent, lastRgbSent;
    private int connectionGeneration;
    public string TaskStreamStatus
    {
        get
        {
            if (!userWantsConnection) return "OFF";
            if (!isConnected) return "LINKING";
#if UNITY_ANDROID && !UNITY_EDITOR
            if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(HeadsetCameraPermission)) return "PERMISSION";
#endif
            if (!cameraAccess || !cameraAccess.IsPlaying) return "NO RGB";
            if (!taskTelemetry || !taskTelemetry.TrackingReady) return "TRACKING";
            if (lastDepthSent > 0 && DeviceSeconds - lastDepthSent < 1) return "SENDING";
            return lastRgbSent > 0 && DeviceSeconds - lastRgbSent < 1 ? "RGB ONLY" : "NO DEPTH";
        }
    }

    [Serializable] private sealed class CameraFrameContext
    {
        public string cmd = "holosync_camera_frame", device_id, session_id, local_world_id, depth_status;
        public string camera_pose_space;
        public long frame_id;
        public int sensor_world_revision = SensorWorldRevision;
        public bool tracking_valid;
        public double capture_device_time_s, depth_capture_device_time_s, transmit_device_time_s;
    }
    private const uint MagicQcam = 0x4D414351; // bytes: Q C A M when written little-endian
    private const ushort ProtocolVersion = 1;
    private const ushort HeaderSize = 136;
    private const int MaxReplyBytes = 256 * 1024;

    private const int FrameFlagHasDepth = 1 << 0;
    private const int DepthMagicDpt2 = 0x44505432; // ASCII "DPT2"
    // Unified outbound framing: [4B BE length][4B BE message type][payload]
    private const int MessageTypeFrame = 1;   // QCAM camera frame (legacy payload)
    private const int MessageTypeCommand = 2; // JSON control command
    private const string HeadsetCameraPermission =
        "horizonos.permission.HEADSET_CAMERA";

    // DPT2 fixed header:
    // magic + headerSize
    // width/height/sourceWidth/sourceHeight/format/byteLength/eye/flags/fovMode
    // createTime/predictedDisplayTime
    // min/max/near/far
    // pose position/rotation
    // fov
    // 4x4 reprojection matrix
    // zBufferParams
    private const int DepthSectionHeaderSize = 200;

    [Header("Passthrough Camera")]
    [SerializeField] private PassthroughCameraAccess cameraAccess;

    [Header("PC Receiver")]
    [SerializeField] private string pcIp = "pc.example.invalid";
    [SerializeField] private int pcPort = 5001;

    [Header("Streaming Settings")]
    [SerializeField, Range(1, 60)] private int targetFps = 30;
    [SerializeField, Range(1, 100)] private int jpgQuality = 55;

    [Header("Depth Map Optional OpenXR")]
    [Tooltip("Assign the DepthManager object with QuestDepthMapProviderOpenXR. Leave empty to send RGB only.")]
    [SerializeField] private QuestDepthMapProviderOpenXR depthMapProvider;

    [Tooltip("Append a DPT2 depth section after the JPG bytes.")]
    [SerializeField] private bool sendDepthMap = true;

    [Header("Connection")]
    [SerializeField] private bool autoReconnect = true;
    [SerializeField] private float reconnectInterval = 2.0f;
    [SerializeField] private int connectTimeoutMs = 3000;

    private readonly SemaphoreSlim sendGate = new SemaphoreSlim(1, 1);
    public bool IsConnected => isConnected;
    public string CurrentIp => pcIp;
    public int CurrentPort => pcPort;

    /// <summary>Master switch for streaming sensor frames (QCAM). Default OFF: connect without sending.</summary>
    public bool StreamEnabled { get; set; } = false;

    public event Action<string> OnStatusChanged;
    public event Action<bool> OnConnectionChanged;

    private TcpClient client;
    private NetworkStream networkStream;
    private Texture2D cpuTexture;
    // isSending allows one pending exposure, including GPU readback and network IO.
    // Neither buffer is reused while a worker or the socket is still reading it.
    private byte[] cameraRgba, frameBuffer;
    private int readbackFailures;
    private const int MaxReadbackFailures = 3;
    private double lastPerfReport;
    private int perfSamples;
    private double perfGpu, perfCopy, perfJpeg, perfWrite, perfAge;


    private struct FrameSendMeta
    {
        public ulong frameId;
        public long timestampMs;

        public int streamW;
        public int streamH;
        public int cameraW;
        public int cameraH;

        public float fx;
        public float fy;
        public float cx;
        public float cy;

        public int sensorW;
        public int sensorH;

        public Pose cameraPose;
        public Pose lensPose;
        public int cameraPosition;
        public long captureXrTimeNs;
        public CameraFrameContext context;
    }

    private struct DepthPacketFrame
    {
        public int width;
        public int height;
        public int sourceWidth;
        public int sourceHeight;
        public int format;
        public byte[] depthBytes;

        public int eyeIndex;
        public int metadataFlags;
        public int fovMode;

        public double createTime;
        public double predictedDisplayTime;

        public float minDepth;
        public float maxDepth;
        public float nearZ;
        public float farZ;

        public Vector3 depthPosition;
        public Quaternion depthRotation;

        public float fovLeft;
        public float fovRight;
        public float fovTop;
        public float fovDown;

        public Matrix4x4 reprojectionMatrix;
        public Vector4 zBufferParams;
    }

    private ulong frameId;
    private float frameTimer;
    private float reconnectTimer;
    private bool isConnected;
    private bool isSending;
    private bool isConnecting;
    private bool userWantsConnection;
    private bool hasLoggedIntrinsicsMapping;

    private void Awake()
    {
        // The observer study has a separate, answer-only transport.
        if (QuestImmersionStudy.Requested)
        {
            if (cameraAccess != null) cameraAccess.enabled = false;
            enabled = false;
            return;
        }
        if (cameraAccess == null)
            cameraAccess = FindObjectOfType<PassthroughCameraAccess>();

        if (cameraAccess == null)
            throw new InvalidOperationException("PassthroughCameraAccess is required.");

        // The device implementation does not successfully start CameraPlay with
        // the SDK's Vector2Int.zero sentinel. Keep the camera disabled until its
        // supported native modes can be queried, then choose the largest mode at
        // runtime instead of hard-coding a resolution in the APK.
        cameraAccess.enabled = false;
        StartCoroutine(ConfigureNativeCameraResolution());
    }

    private IEnumerator ConfigureNativeCameraResolution()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(
                HeadsetCameraPermission))
        {
            Debug.Log("[QCAM CONFIG] Waiting for passthrough camera permission.");
            UnityEngine.Android.Permission.RequestUserPermission(
                HeadsetCameraPermission);
        }

        while (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(
                   HeadsetCameraPermission))
        {
            yield return null;
        }
#endif

        // Let the Meta XR native feature finish its own startup before querying
        // camera modes. Retry briefly because permission can be granted before
        // the native function table is ready.
        yield return null;

        Vector2Int[] supportedResolutions = Array.Empty<Vector2Int>();
        float queryDeadline = Time.realtimeSinceStartup + 10f;
        Exception lastQueryError = null;
        while (supportedResolutions.Length == 0 &&
               Time.realtimeSinceStartup < queryDeadline)
        {
            try
            {
                supportedResolutions =
                    PassthroughCameraAccess.GetSupportedResolutions(
                        cameraAccess.CameraPosition)
                    ?? Array.Empty<Vector2Int>();
                lastQueryError = null;
            }
            catch (Exception exception)
            {
                lastQueryError = exception;
            }

            if (supportedResolutions.Length == 0)
                yield return new WaitForSecondsRealtime(0.25f);
        }

        if (supportedResolutions == null || supportedResolutions.Length == 0)
        {
            Debug.LogError(
                "[QCAM CONFIG] Camera reported no supported resolutions; " +
                "PassthroughCameraAccess will remain disabled." +
                (lastQueryError == null
                    ? string.Empty
                    : $" Last error: {lastQueryError.Message}"));
            yield break;
        }

        string[] modeNames = new string[supportedResolutions.Length];
        for (int i = 0; i < supportedResolutions.Length; i++)
        {
            modeNames[i] =
                $"{supportedResolutions[i].x}x{supportedResolutions[i].y}";
        }

        Debug.Log(
            $"[QCAM CONFIG] Native modes=[{string.Join(", ", modeNames)}].");

        var candidates = new List<Vector2Int>(supportedResolutions);
        candidates.Sort((left, right) =>
        {
            long leftPixels = (long)left.x * left.y;
            long rightPixels = (long)right.x * right.y;
            int byPixels = rightPixels.CompareTo(leftPixels);
            if (byPixels != 0)
                return byPixels;

            int byWidth = right.x.CompareTo(left.x);
            return byWidth != 0 ? byWidth : right.y.CompareTo(left.y);
        });

        foreach (Vector2Int candidate in candidates)
        {
            cameraAccess.RequestedResolution = candidate;
            Debug.Log(
                $"[QCAM CONFIG] Trying native mode " +
                $"{candidate.x}x{candidate.y}.");
            cameraAccess.enabled = true;

            float firstFrameDeadline = Time.realtimeSinceStartup + 5f;
            while (cameraAccess.enabled &&
                   !cameraAccess.IsPlaying &&
                   Time.realtimeSinceStartup < firstFrameDeadline)
            {
                yield return null;
            }

            if (cameraAccess.IsPlaying)
            {
                Vector2Int actual = cameraAccess.CurrentResolution;
                Debug.Log(
                    $"[QCAM CONFIG] Selected working native mode " +
                    $"{actual.x}x{actual.y}.");
                yield break;
            }

            Debug.LogWarning(
                $"[QCAM CONFIG] Native mode {candidate.x}x{candidate.y} " +
                "did not produce a frame; trying the next mode.");
            cameraAccess.enabled = false;
            yield return null;
        }

        Debug.LogError(
            "[QCAM CONFIG] None of the reported native camera modes " +
            "produced a frame. PassthroughCameraAccess remains disabled.");
    }

    private void Start()
    {
        taskDemo = FindFirstObjectByType<QuestSharedSpaceDemo>();
        if (!taskDemo)
        {
            Debug.LogError("[QCAM] Install the HoloSync Quest demo first.");
            enabled = false;
            return;
        }
        StreamEnabled = false;
        if (depthMapProvider != null) depthMapProvider.TaskCameraMode = true;
    }

    private void Update()
    {
        if (taskDemo != null) UpdateTaskConnection();

        if (!isConnected)
        {
            if (userWantsConnection && autoReconnect && !isConnecting)
            {
                reconnectTimer += Time.deltaTime;
                if (reconnectTimer >= reconnectInterval)
                {
                    reconnectTimer = 0f;
                    _ = ConnectToPC();
                }
            }
            return;
        }

        if (networkStream == null || cameraAccess == null || !cameraAccess.IsPlaying)
            return;

        // Sensor stream master switch. Connect without sending until enabled.
        if (!StreamEnabled || (taskDemo != null && string.IsNullOrEmpty(boundWorld)))
            return;

        // Only send when a new camera image arrived. This avoids repeatedly sending the same texture.
        if (!cameraAccess.IsUpdatedThisFrame)
            return;

        frameTimer += Time.deltaTime;
        float interval = 1.0f / Mathf.Max(1, targetFps);
        if (frameTimer >= interval && !isSending)
        {
            frameTimer = 0f;
            CaptureAndSendFrame();
        }
    }

    private void UpdateTaskConnection()
    {
        if (taskClient == null && taskDemo.client != null) taskClient = taskDemo.client.GetComponent<ColorSortClient>();
        if (!TaskCameraRequested())
        {
            if (userWantsConnection) Disconnect();
            StreamEnabled = false;
            if (depthMapProvider != null) depthMapProvider.TaskCameraStreaming = false;
            boundWorld = null;
            lastDepthSent = lastRgbSent = 0;
            return;
        }
        if (!userWantsConnection)
        {
            if (!Uri.TryCreate(taskDemo.client.serverUri, UriKind.Absolute, out var uri)) return;
            pcIp = uri.Host;
            pcPort = 5001;
            userWantsConnection = StreamEnabled = true;
            reconnectTimer = reconnectInterval;
        }
        if (taskTelemetry == null) taskTelemetry = taskDemo.GetComponent<PoseTelemetryReporter>();
        string current = taskTelemetry != null && taskTelemetry.TrackingReady && !taskTelemetry.TrackingOriginUnreliable
            ? taskTelemetry.WorldId : null;
        if (current != boundWorld)
        {
            boundWorld = current;
            boundSince = DeviceSeconds;
            lastDepthSent = lastRgbSent = 0;
            if (depthMapProvider != null) depthMapProvider.InvalidateDepthFrame();
        }
        if (depthMapProvider != null) depthMapProvider.TaskCameraStreaming = isConnected && boundWorld != null;
    }

    private bool TaskCameraRequested()
    {
        var snapshot = taskClient != null && taskClient.Connected ? taskClient.Snapshot : null;
        // Check heartbeat age, not observed-camera age: first capture must be
        // possible while the backend is still waiting for its first observation.
        return snapshot != null && snapshot.camera_ingress == "quest_qcam" &&
            (snapshot.task_mode == "perception_only" || snapshot.task_mode == "stack9") &&
            Time.realtimeSinceStartupAsDouble - taskClient.State.ReceivedAt <= 2;
    }

    private async Task ConnectToPC()
    {
        if (QuestImmersionStudy.Requested) return;
        if (isConnecting)
            return;

        isConnecting = true;
        int generation = connectionGeneration;
        TcpClient newClient = null;

        try
        {
            CloseConnection();

            if (string.IsNullOrWhiteSpace(pcIp))
                throw new Exception("PC IP is empty.");

            if (pcPort <= 0 || pcPort > 65535)
                throw new Exception($"Invalid PC port: {pcPort}");

            SetStatus($"Connecting to {pcIp}:{pcPort}...");

            newClient = new TcpClient(AddressFamily.InterNetwork);
            newClient.NoDelay = true;
            newClient.SendBufferSize = 1 << 20;
            newClient.ReceiveBufferSize = 1 << 20;

            Task connectTask = Task.Run(() => newClient.Connect(pcIp, pcPort));
            Task finishedTask = await Task.WhenAny(connectTask, Task.Delay(connectTimeoutMs));

            if (finishedTask != connectTask)
            {
                try { newClient.Close(); } catch { }
                throw new TimeoutException($"TCP connect timeout after {connectTimeoutMs} ms.");
            }

            // Propagate real connection exception if Connect failed.
            await connectTask;
            if (generation != connectionGeneration || !userWantsConnection)
            {
                newClient.Close();
                return;
            }

            client = newClient;
            networkStream = client.GetStream();
            isConnected = true;
            readbackFailures = 0;
            lastPerfReport = DeviceSeconds;
            perfSamples = 0;
            perfGpu = perfCopy = perfJpeg = perfWrite = perfAge = 0;
            reconnectTimer = 0f;

            OnConnectionChanged?.Invoke(true);
            SetStatus($"Connected to {pcIp}:{pcPort}");
            Debug.Log($"[QuestCameraBinaryTcpStreamer] Connected to {pcIp}:{pcPort}");

            _ = ReadReplyLoop(networkStream);
        }
        catch (Exception e)
        {
            isConnected = false;
            OnConnectionChanged?.Invoke(false);
            try { newClient?.Close(); } catch { }
            SetStatus($"Connection failed: {e.Message}");
            Debug.LogError($"[QuestCameraBinaryTcpStreamer] TCP connection failed: {e}");
        }
        finally
        {
            isConnecting = false;
        }
    }

    private async Task ReadReplyLoop(NetworkStream source)
    {
        try
        {
            while (source == networkStream)
            {
                byte[] lenBytes = await ReadExactAsync(source, 4);
                int jsonLength = IPAddress.NetworkToHostOrder(BitConverter.ToInt32(lenBytes, 0));

                if (jsonLength <= 0 || jsonLength > MaxReplyBytes)
                    throw new IOException($"Invalid QCAM JSON length: {jsonLength}");

                await ReadExactAsync(source, jsonLength);
            }
        }
        catch (ObjectDisposedException)
        {
            // Expected when disconnecting.
        }
        catch (IOException e)
        {
            Debug.LogWarning($"[QuestCameraBinaryTcpStreamer] QCAM read loop ended: {e.Message}");
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[QuestCameraBinaryTcpStreamer] QCAM read loop error: {e.Message}");
        }
        finally
        {
            if (source == networkStream)
            {
                SetStatus("Connection lost.");
                CloseConnection();
            }
        }
    }

    private static async Task<byte[]> ReadExactAsync(NetworkStream stream, int count)
    {
        byte[] buffer = new byte[count];
        int offset = 0;

        while (offset < count)
        {
            int read = await stream.ReadAsync(buffer, offset, count - offset);
            if (read <= 0)
                throw new IOException("TCP stream closed");
            offset += read;
        }

        return buffer;
    }

    private async void CaptureAndSendFrame()
    {
        if (isSending)
            return;

        isSending = true;
        var destination = networkStream;

        try
        {
            Texture cameraTexture = cameraAccess.GetTexture();
            if (cameraTexture == null)
                return;

            int imageWidth = cameraTexture.width;
            int imageHeight = cameraTexture.height;
            Vector2Int currentResolution = cameraAccess.CurrentResolution;
            if (imageWidth != currentResolution.x || imageHeight != currentResolution.y)
            {
                throw new InvalidOperationException(
                    $"Camera texture {imageWidth}x{imageHeight} does not match " +
                    $"CurrentResolution {currentResolution.x}x{currentResolution.y}. " +
                    "Refusing to resize or crop the frame.");
            }

            FrameSendMeta meta = MakeFrameSendMeta(imageWidth, imageHeight, cameraAccess.GetCameraPose());
            if (taskDemo != null && meta.context == null) return;
            // Freeze the latest depth bytes, timestamp and projection before any
            // await. A later readback must not pair a new depth pose with this RGB.
            DepthPacketFrame depthPacket;
            string depthStatus = TryBuildDepthPacket(meta, out depthPacket);
            bool hasDepth = depthStatus == "qualified";
            if (meta.context != null) meta.context.depth_status = depthStatus;

            double begin = DeviceSeconds, read = begin, copied = begin;
            byte[] jpgBytes;
            if (SystemInfo.supportsAsyncGPUReadback && readbackFailures < MaxReadbackFailures)
            {
                // MRUK's native camera texture is RGBA8. Read it without
                // rescaling, blitting or changing its sRGB/UNorm interpretation.
                var format = cameraTexture.graphicsFormat;
                var request = await AsyncGPUReadback.RequestAsync(cameraTexture, 0);
                if (!this || destination != networkStream || !StreamEnabled) return;
                read = DeviceSeconds;
                int size = checked(imageWidth * imageHeight * 4);
                if (request.hasError || request.GetData<byte>().Length != size)
                {
                    // Never read a newer texture under this exposure's metadata.
                    if (++readbackFailures == MaxReadbackFailures)
                        Debug.LogWarning("[QCAM] Async RGB readback failed repeatedly. Switching to compatibility capture on next frame.");
                    return;
                }
                readbackFailures = 0;
                if (cameraRgba == null || cameraRgba.Length != size) cameraRgba = new byte[size];
                request.GetData<byte>().CopyTo(cameraRgba);
                copied = DeviceSeconds;
                int quality = jpgQuality;
                byte[] pixels = cameraRgba;
                // Unity's EncodeArrayToJPG is thread safe. Keep texture access,
                // tracking checks and event callbacks on Unity's main thread.
                jpgBytes = await Task.Run(() => ImageConversion.EncodeArrayToJPG(
                    pixels, format, (uint)imageWidth, (uint)imageHeight, 0, quality));
                if (!this || destination != networkStream || !StreamEnabled) return;
            }
            else
            {
                jpgBytes = EncodeFullCameraTexture(cameraTexture);
            }
            if (jpgBytes == null || jpgBytes.Length == 0) throw new IOException("Empty camera JPEG.");
            double encoded = DeviceSeconds;
            int flags = hasDepth ? FrameFlagHasDepth : 0;

            byte[] header = BuildHeader(jpgBytes.Length, flags, meta);
            if (await SendFramePacket(destination, meta.context, header, jpgBytes, hasDepth ? (DepthPacketFrame?)depthPacket : null)
                && meta.context != null && destination == networkStream)
            {
                double now = DeviceSeconds;
                lastRgbSent = now;
                if (hasDepth) lastDepthSent = now;
                perfSamples++;
                perfGpu += read - begin;
                perfCopy += copied - read;
                perfJpeg += encoded - copied;
                perfWrite += now - encoded;
                perfAge += now - meta.context.capture_device_time_s;
                if (now - lastPerfReport >= 5)
                {
                    double ms = 1000.0 / perfSamples;
                    Debug.Log($"[QCAM PERF] sent_hz={perfSamples / (now - lastPerfReport):F1} " +
                        $"gpu_wait_ms={perfGpu*ms:F1} copy_ms={perfCopy*ms:F1} jpeg_wait_ms={perfJpeg*ms:F1} " +
                        $"socket_wait_ms={perfWrite*ms:F1} capture_to_write_ms={perfAge*ms:F1}");
                    lastPerfReport = now;
                    perfSamples = 0;
                    perfGpu = perfCopy = perfJpeg = perfWrite = perfAge = 0;
                }
            }
        }
        catch (Exception e)
        {
            SetStatus($"Send failed: {e.Message}");
            Debug.LogError($"[QuestCameraBinaryTcpStreamer] Send frame failed: {e}");
            if (networkStream == destination) CloseConnection();
        }
        finally
        {
            isSending = false;
        }
    }

    private byte[] EncodeFullCameraTexture(Texture cameraTexture)
    {
        int imageWidth = cameraTexture.width;
        int imageHeight = cameraTexture.height;
        EnsureCpuTexture(imageWidth, imageHeight);

        if (cameraTexture is RenderTexture cameraRenderTexture)
        {
            RenderTexture previous = RenderTexture.active;
            try
            {
                RenderTexture.active = cameraRenderTexture;
                cpuTexture.ReadPixels(new Rect(0, 0, imageWidth, imageHeight), 0, 0);
            }
            finally
            {
                RenderTexture.active = previous;
            }
        }
        else if (cameraTexture is Texture2D cameraTexture2D)
        {
            cpuTexture.SetPixels32(cameraTexture2D.GetPixels32());
        }
        else
        {
            throw new InvalidOperationException(
                $"Unsupported camera texture type {cameraTexture.GetType().Name}.");
        }

        return cpuTexture.EncodeToJPG(jpgQuality);
    }

    private void EnsureCpuTexture(int width, int height)
    {
        if (cpuTexture != null && cpuTexture.width == width && cpuTexture.height == height)
            return;

        if (cpuTexture != null)
            Destroy(cpuTexture);

        cpuTexture = new Texture2D(width, height, TextureFormat.RGB24, false);
        Debug.Log($"[QCAM IMAGE] Full camera frame passthrough enabled: {width}x{height}; no resize or crop.");
    }

    private FrameSendMeta MakeFrameSendMeta(int imageWidth, int imageHeight, Pose cameraWorldPose)
    {
        var intr = cameraAccess.Intrinsics;
        Vector2Int currentResolution = cameraAccess.CurrentResolution;
        Vector2Int sensorResolution = intr.SensorResolution;

        Rect sensorCropRegion = CalculateSensorCropRegion(sensorResolution, currentResolution);
        float outputScaleX = imageWidth / sensorCropRegion.width;
        float outputScaleY = imageHeight / sensorCropRegion.height;

        // PassthroughCameraAccess center-crops the physical sensor to CurrentResolution.
        // Principal point coordinates therefore have to be translated by the crop origin
        // before the cropped image is resized to the network stream resolution.
        float fx = intr.FocalLength.x * outputScaleX;
        float fy = intr.FocalLength.y * outputScaleY;
        float cx = (intr.PrincipalPoint.x - sensorCropRegion.x) * outputScaleX;
        float cy = (intr.PrincipalPoint.y - sensorCropRegion.y) * outputScaleY;

        if (!hasLoggedIntrinsicsMapping)
        {
            Debug.Log(
                $"[QCAM INTRINSICS] sensor={sensorResolution.x}x{sensorResolution.y}, " +
                $"camera={currentResolution.x}x{currentResolution.y}, " +
                $"crop=({sensorCropRegion.x:0.###},{sensorCropRegion.y:0.###}," +
                $"{sensorCropRegion.width:0.###},{sensorCropRegion.height:0.###}), " +
                $"stream={imageWidth}x{imageHeight}, " +
                $"K=({fx:0.###},{fy:0.###},{cx:0.###},{cy:0.###})");
            hasLoggedIntrinsicsMapping = true;
        }

        ulong thisFrameId = frameId++;
        long captureXrTimeNs = 0;
        CameraFrameContext context = null;
        if (taskDemo != null && taskDemo.rig != null && taskDemo.rig.trackingSpace &&
            taskTelemetry != null && taskTelemetry.TrackingReady && !string.IsNullOrEmpty(boundWorld) &&
            boundWorld == taskTelemetry.WorldId && Quaternion.Dot(cameraWorldPose.rotation, cameraWorldPose.rotation) > .99f)
        {
            // PCA has paired UTC and XrTime stamps for one exposure. Convert the public UTC
            // stamp to the same device Stopwatch domain used by UDP clock synchronization.
            double age = (DateTime.UtcNow - cameraAccess.Timestamp).TotalSeconds;
            double captured = DeviceSeconds - age;
            if (age >= 0 && age <= .5 && captured >= boundSince)
            {
                if (CameraXrTimestamp?.GetValue(cameraAccess) is long ns) captureXrTimeNs = ns;
                // GetCameraPose already returns the exposure-time lens pose in Unity world,
                // including MRUK world lock. Applying trackingSpace here would move it twice.
                // Both QCAM modes preserve SDK bottom-origin principal point.
                // The receiver converts cy to its decoded JPEG convention once.
                context = new CameraFrameContext { frame_id = (long)thisFrameId, device_id = taskTelemetry.DeviceId,
                    session_id = taskTelemetry.SessionId, local_world_id = boundWorld, camera_pose_space = "unity_world", tracking_valid = true,
                    capture_device_time_s = captured };
            }
        }

        FrameSendMeta meta = new FrameSendMeta
        {
            frameId = thisFrameId,
            timestampMs = ToUnixMilliseconds(cameraAccess.Timestamp),

            streamW = imageWidth,
            streamH = imageHeight,
            cameraW = currentResolution.x,
            cameraH = currentResolution.y,

            fx = fx,
            fy = fy,
            cx = cx,
            cy = cy,

            sensorW = sensorResolution.x,
            sensorH = sensorResolution.y,

            cameraPose = cameraWorldPose,
            lensPose = intr.LensOffset,
            cameraPosition = (int)cameraAccess.CameraPosition,
            captureXrTimeNs = captureXrTimeNs, context = context
        };

        return meta;
    }

    /// <summary>
    /// Mirrors PassthroughCameraAccess.CalcSensorCropRegion so the intrinsics sent
    /// with a frame describe the same center-cropped pixels returned by GetTexture().
    /// </summary>
    private static Rect CalculateSensorCropRegion(
        Vector2Int sensorResolution,
        Vector2Int currentResolution)
    {
        if (sensorResolution.x <= 0 || sensorResolution.y <= 0)
            throw new InvalidOperationException("Passthrough camera sensor resolution is invalid.");

        if (currentResolution.x <= 0 || currentResolution.y <= 0)
            throw new InvalidOperationException("Passthrough camera output resolution is invalid.");

        Vector2 scaleFactor = new Vector2(
            (float)currentResolution.x / sensorResolution.x,
            (float)currentResolution.y / sensorResolution.y);
        float maxScale = Mathf.Max(scaleFactor.x, scaleFactor.y);
        if (maxScale <= 0f)
            throw new InvalidOperationException("Passthrough camera crop scale is invalid.");

        scaleFactor /= maxScale;
        return new Rect(
            sensorResolution.x * (1f - scaleFactor.x) * 0.5f,
            sensorResolution.y * (1f - scaleFactor.y) * 0.5f,
            sensorResolution.x * scaleFactor.x,
            sensorResolution.y * scaleFactor.y);
    }

    private string TryBuildDepthPacket(FrameSendMeta meta, out DepthPacketFrame packet)
    {
        packet = default;

        if (!sendDepthMap)
            return "disabled";

        // DPT2 uses raw OpenXR measurements in the depth camera frame.
        if (depthMapProvider == null) return "provider_missing";
        if (!depthMapProvider.isActiveAndEnabled && meta.context != null)
            return depthMapProvider.TaskDepthStatus == "shader_missing" ? "shader_missing" : "provider_inactive";
        if (!depthMapProvider.TryGetLatestDepth(out var rawFrame))
            return depthMapProvider.TaskDepthStatus == "qualified" ? "waiting_for_new_frame" : depthMapProvider.TaskDepthStatus;

        if (meta.context != null)
        {
            if (rawFrame.eyeIndex != meta.cameraPosition) return "eye_mismatch";
            string reason = CheckTaskDepthTimes(meta.captureXrTimeNs, rawFrame.captureXrTimeNs,
                meta.context.capture_device_time_s, boundSince, DeviceSeconds, out double depthTime);
            if (reason != "qualified") return reason;
            meta.context.depth_capture_device_time_s = depthTime;
        }

        packet = new DepthPacketFrame
        {
            width = rawFrame.width,
            height = rawFrame.height,
            sourceWidth = rawFrame.sourceWidth,
            sourceHeight = rawFrame.sourceHeight,
            format = rawFrame.format,
            depthBytes = rawFrame.depthBytes,

            eyeIndex = rawFrame.eyeIndex,
            metadataFlags = rawFrame.metadataFlags,
            fovMode = rawFrame.fovMode,
            createTime = rawFrame.createTime,
            predictedDisplayTime = rawFrame.predictedDisplayTime,

            minDepth = rawFrame.minDepth,
            maxDepth = rawFrame.maxDepth,
            nearZ = rawFrame.nearZ,
            farZ = rawFrame.farZ,

            depthPosition = rawFrame.depthPosition,
            depthRotation = rawFrame.depthRotation,

            fovLeft = rawFrame.fovLeft,
            fovRight = rawFrame.fovRight,
            fovTop = rawFrame.fovTop,
            fovDown = rawFrame.fovDown,

            reprojectionMatrix = rawFrame.reprojectionMatrix,
            zBufferParams = rawFrame.zBufferParams
        };

        if (meta.frameId % 30 == 0)
        {
            Debug.LogWarning(
                $"[QCAM DEPTH] frame={meta.frameId}, RGB-eye={meta.cameraPosition}, " +
                $"Depth-eye={packet.eyeIndex}, output={packet.width}x{packet.height}, " +
                $"source={packet.sourceWidth}x{packet.sourceHeight}, format={packet.format}, " +
                $"flags=0x{packet.metadataFlags:X}, bytes={packet.depthBytes.Length}"
            );
        }

        return "qualified";
    }

    public static string CheckTaskDepthTimes(long rgbXrNs, long depthXrNs, double rgbDeviceTime,
        double worldBoundAt, double now, out double depthDeviceTime)
    {
        depthDeviceTime = 0;
        if (rgbXrNs <= 0) return "rgb_timestamp_missing";
        if (depthXrNs <= 0) return "timestamp_missing";
        long deltaNs = depthXrNs - rgbXrNs;
        if (Math.Abs(deltaNs) > 150_000_000L) return "pair_skew";
        double candidate = rgbDeviceTime + deltaNs * 1e-9;
        if (candidate < worldBoundAt) return "before_world_binding";
        if (candidate > now) return "future_capture";
        if (now - candidate > .5) return "stale_capture";
        depthDeviceTime = candidate;
        return "qualified";
    }

    private byte[] BuildHeader(int jpgLength, int flags, FrameSendMeta meta)
    {
        byte[] header = new byte[HeaderSize];

        using (var ms = new MemoryStream(header))
        using (var bw = new BinaryWriter(ms))
        {
            bw.Write(MagicQcam);
            bw.Write(ProtocolVersion);
            bw.Write(HeaderSize);
            bw.Write(meta.frameId);
            bw.Write(meta.timestampMs);

            bw.Write(meta.streamW);
            bw.Write(meta.streamH);
            bw.Write(meta.cameraW);
            bw.Write(meta.cameraH);

            bw.Write(meta.fx);
            bw.Write(meta.fy);
            bw.Write(meta.cx);
            bw.Write(meta.cy);

            bw.Write(meta.sensorW);
            bw.Write(meta.sensorH);

            WritePose(bw, meta.cameraPose);
            WritePose(bw, meta.lensPose);

            bw.Write(meta.cameraPosition);
            bw.Write(jpgQuality);
            bw.Write(jpgLength);
            bw.Write(flags);
        }

        return header;
    }

    private static void WritePose(BinaryWriter bw, Pose pose)
    {
        bw.Write(pose.position.x);
        bw.Write(pose.position.y);
        bw.Write(pose.position.z);
        bw.Write(pose.rotation.x);
        bw.Write(pose.rotation.y);
        bw.Write(pose.rotation.z);
        bw.Write(pose.rotation.w);
    }

    private static long ToUnixMilliseconds(DateTime dt)
    {
        if (dt == DateTime.MinValue)
            return 0;

        if (dt.Kind == DateTimeKind.Unspecified)
            dt = DateTime.SpecifyKind(dt, DateTimeKind.Utc);
        else
            dt = dt.ToUniversalTime();

        return new DateTimeOffset(dt).ToUnixTimeMilliseconds();
    }

    private async Task<bool> SendFramePacket(
        NetworkStream destination,
        CameraFrameContext context,
        byte[] header,
        byte[] jpgBytes,
        DepthPacketFrame? nullableDepthFrame)
    {
        if (destination == null || header == null || jpgBytes == null)
            return false;

        await sendGate.WaitAsync();
        try
        {
            if (destination != networkStream) return false;
            byte[] json = null;
            if (context != null)
            {
                if (!TaskCameraRequested() || !taskTelemetry || !taskTelemetry.TrackingReady || taskTelemetry.TrackingOriginUnreliable ||
                    context.session_id != taskTelemetry.SessionId || context.local_world_id != taskTelemetry.WorldId ||
                    context.capture_device_time_s < boundSince) return false;
                context.transmit_device_time_s = DeviceSeconds;
                if (context.transmit_device_time_s - context.capture_device_time_s > .5) return false;
                json = Encoding.UTF8.GetBytes(JsonUtility.ToJson(context));
            }
            bool hasDepth =
                nullableDepthFrame.HasValue &&
                nullableDepthFrame.Value.depthBytes != null &&
                nullableDepthFrame.Value.depthBytes.Length > 0;

            int depthSectionLength = hasDepth
                ? DepthSectionHeaderSize + nullableDepthFrame.Value.depthBytes.Length
                : 0;

            int payloadLength = 4 + header.Length + jpgBytes.Length + depthSectionLength;
            // The command and QCAM frame retain their own BE length/type pairs.
            // Submit their concatenated bytes once instead of resuming Unity's
            // synchronization context after up to eight individual socket writes.
            int total = (json == null ? 0 : 8 + json.Length) + 4 + payloadLength;
            if (frameBuffer == null || frameBuffer.Length < total)
                frameBuffer = new byte[Mathf.NextPowerOfTwo(total)];
            int offset = 0;
            if (json != null)
            {
                WriteIntBE(frameBuffer, ref offset, 4 + json.Length);
                WriteIntBE(frameBuffer, ref offset, MessageTypeCommand);
                AppendFrameBytes(json, ref offset);
            }
            WriteIntBE(frameBuffer, ref offset, payloadLength);
            WriteIntBE(frameBuffer, ref offset, MessageTypeFrame);
            AppendFrameBytes(header, ref offset);
            AppendFrameBytes(jpgBytes, ref offset);
            if (hasDepth)
            {
                DepthPacketFrame depthFrame = nullableDepthFrame.Value;
                AppendFrameBytes(BuildDepthSectionHeader(depthFrame), ref offset);
                AppendFrameBytes(depthFrame.depthBytes, ref offset);
            }
            await destination.WriteAsync(frameBuffer, 0, offset);
            return true;
        }
        finally
        {
            sendGate.Release();
        }
    }

    private void AppendFrameBytes(byte[] source, ref int offset)
    {
        Buffer.BlockCopy(source, 0, frameBuffer, offset, source.Length);
        offset += source.Length;
    }

    private static byte[] BuildDepthSectionHeader(DepthPacketFrame depthFrame)
    {
        byte[] buffer = new byte[DepthSectionHeaderSize];
        int offset = 0;

        WriteIntBE(buffer, ref offset, DepthMagicDpt2);
        WriteIntBE(buffer, ref offset, DepthSectionHeaderSize);

        WriteIntBE(buffer, ref offset, depthFrame.width);
        WriteIntBE(buffer, ref offset, depthFrame.height);
        WriteIntBE(buffer, ref offset, depthFrame.sourceWidth);
        WriteIntBE(buffer, ref offset, depthFrame.sourceHeight);
        WriteIntBE(buffer, ref offset, depthFrame.format);
        WriteIntBE(buffer, ref offset, depthFrame.depthBytes.Length);
        WriteIntBE(buffer, ref offset, depthFrame.eyeIndex);
        WriteIntBE(buffer, ref offset, depthFrame.metadataFlags);
        WriteIntBE(buffer, ref offset, depthFrame.fovMode);

        WriteDoubleBE(buffer, ref offset, depthFrame.createTime);
        WriteDoubleBE(buffer, ref offset, depthFrame.predictedDisplayTime);

        WriteFloatBE(buffer, ref offset, depthFrame.minDepth);
        WriteFloatBE(buffer, ref offset, depthFrame.maxDepth);
        WriteFloatBE(buffer, ref offset, depthFrame.nearZ);
        WriteFloatBE(buffer, ref offset, depthFrame.farZ);

        WriteFloatBE(buffer, ref offset, depthFrame.depthPosition.x);
        WriteFloatBE(buffer, ref offset, depthFrame.depthPosition.y);
        WriteFloatBE(buffer, ref offset, depthFrame.depthPosition.z);

        WriteFloatBE(buffer, ref offset, depthFrame.depthRotation.x);
        WriteFloatBE(buffer, ref offset, depthFrame.depthRotation.y);
        WriteFloatBE(buffer, ref offset, depthFrame.depthRotation.z);
        WriteFloatBE(buffer, ref offset, depthFrame.depthRotation.w);

        WriteFloatBE(buffer, ref offset, depthFrame.fovLeft);
        WriteFloatBE(buffer, ref offset, depthFrame.fovRight);
        WriteFloatBE(buffer, ref offset, depthFrame.fovTop);
        WriteFloatBE(buffer, ref offset, depthFrame.fovDown);

        WriteMatrixBE(buffer, ref offset, depthFrame.reprojectionMatrix);

        WriteFloatBE(buffer, ref offset, depthFrame.zBufferParams.x);
        WriteFloatBE(buffer, ref offset, depthFrame.zBufferParams.y);
        WriteFloatBE(buffer, ref offset, depthFrame.zBufferParams.z);
        WriteFloatBE(buffer, ref offset, depthFrame.zBufferParams.w);

        if (offset != DepthSectionHeaderSize)
            throw new InvalidDataException(
                $"DPT2 header size mismatch: wrote {offset}, expected {DepthSectionHeaderSize}"
            );

        return buffer;
    }

    private static void WriteMatrixBE(
        byte[] buffer,
        ref int offset,
        Matrix4x4 matrix)
    {
        for (int row = 0; row < 4; row++)
        {
            for (int column = 0; column < 4; column++)
                WriteFloatBE(buffer, ref offset, matrix[row, column]);
        }
    }

    private static void WriteDoubleBE(
        byte[] buffer,
        ref int offset,
        double value)
    {
        byte[] bytes = BitConverter.GetBytes(value);

        if (BitConverter.IsLittleEndian)
            Array.Reverse(bytes);

        Buffer.BlockCopy(bytes, 0, buffer, offset, 8);
        offset += 8;
    }

    private static void WriteIntBE(byte[] buffer, ref int offset, int value)
    {
        buffer[offset + 0] = (byte)((value >> 24) & 0xFF);
        buffer[offset + 1] = (byte)((value >> 16) & 0xFF);
        buffer[offset + 2] = (byte)((value >> 8) & 0xFF);
        buffer[offset + 3] = (byte)(value & 0xFF);
        offset += 4;
    }

    private static void WriteFloatBE(byte[] buffer, ref int offset, float value)
    {
        byte[] bytes = BitConverter.GetBytes(value);

        if (BitConverter.IsLittleEndian)
            Array.Reverse(bytes);

        Buffer.BlockCopy(bytes, 0, buffer, offset, 4);
        offset += 4;
    }

    public void Disconnect()
    {
        connectionGeneration++;
        userWantsConnection = false;
        CloseConnection();
        OnConnectionChanged?.Invoke(false);
        SetStatus("Disconnected.");
    }

    private void CloseConnection()
    {
        if (taskDemo != null && depthMapProvider != null) depthMapProvider.TaskCameraStreaming = false;
        try { networkStream?.Close(); } catch { }
        try { client?.Close(); } catch { }

        networkStream = null;
        client = null;
        isConnected = false;
    }

    private void SetStatus(string msg)
    {
        Debug.Log($"[QuestCameraBinaryTcpStreamer] {msg}");
        OnStatusChanged?.Invoke(msg);
    }

    private void OnDestroy()
    {
        connectionGeneration++;
        userWantsConnection = false;
        CloseConnection();

        if (cpuTexture != null)
        {
            Destroy(cpuTexture);
            cpuTexture = null;
        }
    }
}
