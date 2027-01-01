using System;
using System.IO;
using System.Threading.Tasks;
using HoloSync;
using TMPro;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

/// <summary>Quest adapter: shared-scene transport is independent of camera streaming.</summary>
[DefaultExecutionOrder(10000)]
public sealed class QuestSharedSpaceDemo : MonoBehaviour
{
    private const string PoseFrameId = "unity_center_eye";
    private const float TaskPanelRelativeScale = .8f;
    public SharedSceneClient client;
    public SharedSceneView sceneView;
    public OVRCameraRig rig;
    [HideInInspector] public TMP_Text statusText; // Legacy HUD reference used by the scene migration.
    public QuestControlPanel controlPanel;
    public LineRenderer pointer;
    public string serverHost = "pc.example.invalid";
    public int serverPort = 8765;
    [Header("OTS pose capture")]
    public string telemetryHost = "pc.example.invalid";
    public int telemetryPort = 42123;
    public bool enablePoseTelemetry = true;
    [Tooltip("Optional: reuse the camera UI's saved PC address. The HoloSync port and socket remain independent.")]
    public bool useExistingPcAddress = false;
    public bool connectOnStart = true;
    public float updateRate = 15;
    public Vector3 statusPanelOffset = new Vector3(-.08f, .06f, .18f);
    [Range(.25f, 1f)] public float statusPanelScale = .525f;

    private int connectionGeneration;
    private PoseTelemetryReporter telemetry;
    private FileRegistrationProvider registration;
    private OVRDisplay subscribedDisplay;
    private bool originFaultLatched;
    private bool contextObserved;
    private long observedRegistrationRevision;
    private string lastAction;
    private ColorSortClient colorTasks;
    private QuestTaskNavigation taskPanel;
    private QuestStack9Panel station;
    private QuestTwinMesh predictedArm;
    private readonly QuestTrackMarker[] stackTargets = new QuestTrackMarker[QuestStack9Panel.MarkerCapacity];
    private readonly QuestTrackMarker[] previewTargets = new QuestTrackMarker[QuestStack9Panel.MarkerCapacity];
    private QuestStack9State.Target[] lastTargets;
    private bool showingPreview;
    private int visibleRange;
    private double sampleStart, previousFrame, previousReport, maxFrameGap, maxReportGap;
    private int frames, reports;
    private ColorSortSnapshot acceptedReport;
    private bool compact;
    private bool taskPanelPinned, draggingTaskPanel;
    private float titleRayDistance;
    private Vector3 titleGrabOffset;
    private string endpointOverride;
    private bool configurationValid = true;

    private struct SpatialCommandContext
    {
        public int connection;
        public long tracking;
        public long registration;
    }

    private void Start()
    {
        if (client == null || sceneView == null || rig == null)
        {
            Debug.LogError("[HoloSync] Quest demo requires a client, scene view, and OVRCameraRig.");
            enabled = false;
            return;
        }

        try
        {
            string path = Path.Combine(Application.persistentDataPath, "holosync.json");
            if (File.Exists(path))
            {
                var settings = DeviceEndpointOverride.Load(path,
                    new UriBuilder("ws", serverHost, serverPort).Uri.AbsoluteUri, telemetryHost, telemetryPort);
                endpointOverride = settings.serverUri;
                // A server-only override should move both streams to the same PC.
                // Keep the explicit collector override for split-host installations.
                var supplied = JsonUtility.FromJson<DeviceEndpointOverride>(File.ReadAllText(path));
                telemetryHost = string.IsNullOrWhiteSpace(supplied.poseCollectorHost)
                    ? new Uri(endpointOverride).Host : settings.poseCollectorHost;
                telemetryPort = settings.poseCollectorPort;
            }
        }
        catch (Exception ex)
        {
            configurationValid = false;
            enablePoseTelemetry = false;
            lastAction = "Correct holosync.json: " + ex.Message;
            Debug.LogError("[HoloSync] " + lastAction);
        }

        string id = PlayerPrefs.GetString("HoloSync.DeviceId", "");
        if (string.IsNullOrEmpty(id))
        {
            id = "quest-" + Guid.NewGuid().ToString("N").Substring(0, 12);
            PlayerPrefs.SetString("HoloSync.DeviceId", id);
            PlayerPrefs.Save();
        }

        client.deviceId = Application.isEditor ? id + "-editor" : id;
        telemetry = GetComponent<PoseTelemetryReporter>();
        if (telemetry == null) telemetry = gameObject.AddComponent<PoseTelemetryReporter>();
        telemetry.expectedPoseFrameId = PoseFrameId;
        telemetry.Configure(client.deviceId, rig.centerEyeAnchor,
            enablePoseTelemetry ? telemetryHost : "", telemetryPort);
        if (!Application.isEditor)
        {
            registration = GetComponent<FileRegistrationProvider>();
            if (registration == null) registration = gameObject.AddComponent<FileRegistrationProvider>();
            registration.allowSynthetic = false;
            registration.ConfigureIdentity(client.deviceId, telemetry.WorldId, PoseFrameId);
            telemetry.LocalWorldChanged += OnLocalWorldChanged;
            subscribedDisplay = OVRManager.display;
            if (subscribedDisplay != null) subscribedDisplay.RecenteredPose += OnQuestRecentered;
            var sharedRoot = sceneView.sharedRoot.GetComponent<SharedSpaceRoot>();
            if (sharedRoot != null) sharedRoot.SetRegistrationProvider(registration);
        }
        client.Disconnected += OnDisconnected;
        ApplySpatialSafety();
        if (!SetupStatusPanel()) { enabled = false; return; }
        colorTasks = ColorSortClient.Ensure(client);
        // Keep the transport and calibrated right-hand dock, but never create the old
        // task UI or enable virtual-cube controls while waiting for a station report.
        controlPanel.gameObject.SetActive(false);
        taskPanel = QuestTaskNavigation.Create(controlPanel.transform.parent);
        station = new QuestStack9Panel(taskPanel, client, FindFirstObjectByType<QuestCameraBinaryTcpStreamer>(), Connect);
        client.ColorSortSnapshotReceived += ReceiveTask;
        FollowTaskPanel();
        if (connectOnStart) Connect();
    }

    private bool SetupStatusPanel()
    {
        if (controlPanel == null)
        {
            Debug.LogError("[HoloSync] Refresh the Quest control panel in the HoloSync menu before building.");
            return false;
        }
        controlPanel.transform.SetParent(rig.rightControllerAnchor, false);
        controlPanel.Follow(rig.rightControllerAnchor, rig.centerEyeAnchor, statusPanelOffset, statusPanelScale);
        return true;
    }

    public void Connect()
    {
        if (!configurationValid)
        {
            lastAction = "Correct holosync.json, then restart this application";
            if (client != null) client.Disconnect(lastAction);
            return;
        }
        if (client == null)
        {
            lastAction = "HoloSync client is not configured";
            return;
        }
        if (client.IsReady || client.Status == "Connecting" || client.Status == "Waiting for scene")
        {
            lastAction = client.IsReady ? "Already connected" : "Connection is already in progress";
            return;
        }

        try
        {
            if (!TryBuildServerUri(out string uri, out string error))
            {
                lastAction = error;
                Debug.LogWarning("[HoloSync] " + error);
                return;
            }

            client.serverUri = uri;
            lastAction = "Connecting to " + uri;
            client.Connect();
        }
        catch (Exception ex)
        {
            lastAction = "Connection setup failed: " + ex.Message;
            Debug.LogWarning("[HoloSync] " + lastAction);
        }
    }

    private bool TryBuildServerUri(out string uri, out string error)
    {
        uri = null;
        error = null;
        if (!string.IsNullOrEmpty(endpointOverride)) { uri = endpointOverride; return true; }
        if (serverPort < 1 || serverPort > 65535)
        {
            error = "Invalid HoloSync server port (expected 1–65535)";
            return false;
        }

        string host = serverHost;
        if (useExistingPcAddress && !Application.isEditor)
        {
            host = PlayerPrefs.GetString("QuestCamera_PC_IP", "");
            if (string.IsNullOrWhiteSpace(host))
            {
                var streamer = FindFirstObjectByType<QuestCameraBinaryTcpStreamer>();
                host = streamer != null ? streamer.CurrentIp : serverHost;
            }
        }

        host = host == null ? "" : host.Trim();
        if (string.IsNullOrWhiteSpace(host) || host.Contains("://") || host.Contains("/") || host.Contains("\\") || host.Contains("@") || Uri.CheckHostName(host) == UriHostNameType.Unknown)
        {
            error = "PC server IP is missing or invalid; check holosync.json";
            return false;
        }

        try
        {
            var candidate = new UriBuilder("ws", host, serverPort).Uri;
            if (!Application.isEditor && candidate.IsLoopback)
            {
                error = "PC server IP is not set (a loopback address points to the Quest itself)";
                return false;
            }
            if (!Uri.TryCreate(candidate.AbsoluteUri, UriKind.Absolute, out Uri parsed) || (parsed.Scheme != "ws" && parsed.Scheme != "wss"))
            {
                error = "HoloSync server address is invalid";
                return false;
            }
            uri = parsed.AbsoluteUri;
            return true;
        }
        catch (Exception ex)
        {
            error = "HoloSync server address is invalid: " + ex.Message;
            return false;
        }
    }

    private bool RightControllerTracked => Application.isEditor ||
        (OVRInput.GetControllerPositionTracked(OVRInput.Controller.RTouch) &&
         OVRInput.GetControllerOrientationTracked(OVRInput.Controller.RTouch));
    private bool LeftControllerTracked => Application.isEditor ||
        (OVRInput.GetControllerPositionTracked(OVRInput.Controller.LTouch) &&
         OVRInput.GetControllerOrientationTracked(OVRInput.Controller.LTouch));

    private void OnDisconnected()
    {
        HideTargets();
        acceptedReport = null;
        station?.Disconnect();
        connectionGeneration++;
    }

    private void HideTargets()
    {
        var pool = showingPreview ? previewTargets : stackTargets;
        for (int i = 0; i < visibleRange; i++) if (pool[i] != null) pool[i].Hide();
        lastTargets = null;
        visibleRange = 0;
    }

    private void ReceiveTask(string raw)
    {
        // ColorSortClient is subscribed first. Ignore a packet it rejected, even
        // if the rejected payload contains an apparently newer operator prompt.
        var current = colorTasks.Snapshot;
        if (current == null || current == acceptedReport) return;
        acceptedReport = current;
        double now = Time.realtimeSinceStartupAsDouble;
        if (previousReport > 0) maxReportGap = Math.Max(maxReportGap, now - previousReport);
        previousReport = now;
        reports++;
        station.Receive(raw, current);
    }

    private void OnLocalWorldChanged(string worldId)
    {
        DockTaskPanel();
        if (registration != null)
        {
            registration.ConfigureIdentity(client.deviceId, worldId, PoseFrameId);
            if (sceneView != null && sceneView.sharedRoot != null)
                sceneView.sharedRoot.gameObject.SetActive(false);
            if (client != null) client.Disconnect("Tracking world changed; register this session again");
        }
    }

    private void OnQuestRecentered()
    {
        if (telemetry != null) telemetry.NotifyTrackingOriginChanged("Quest recentered; re-register this local world");
    }

    private void OnDestroy()
    {
        if (client != null) client.Disconnected -= OnDisconnected;
        if (client != null) client.ColorSortSnapshotReceived -= ReceiveTask;
        if (telemetry != null) telemetry.LocalWorldChanged -= OnLocalWorldChanged;
        if (subscribedDisplay != null) subscribedDisplay.RecenteredPose -= OnQuestRecentered;
        predictedArm?.Dispose();
    }

    private void OnDisable()
    {
        predictedArm?.Hide();
        DockTaskPanel();
        HideTargets();
        if (pointer != null) pointer.enabled = false;
        if (client != null) client.Disconnect();
    }

    private void OnApplicationPause(bool paused)
    {
        previousFrame = previousReport = sampleStart = maxFrameGap = maxReportGap = 0;
        frames = reports = 0;
        if (paused)
        {
            DockTaskPanel();
            HideTargets();
            if (client != null) client.Disconnect("Paused; click right stick to reconnect");
        }
    }

    private void Update()
    {
        if (client == null || sceneView == null || rig == null) return;
        ApplySpatialSafety();
        station?.Refresh();
        bool tracked = RightControllerTracked;
        bool togglePanel = tracked && OVRInput.GetDown(OVRInput.Button.One, OVRInput.Controller.RTouch);
        bool reconnect = tracked && OVRInput.GetDown(OVRInput.Button.PrimaryThumbstick, OVRInput.Controller.RTouch);

#if ENABLE_INPUT_SYSTEM
        if (Application.isEditor && Keyboard.current != null)
        {
            togglePanel |= Keyboard.current.pKey.wasPressedThisFrame;
            reconnect |= Keyboard.current.cKey.wasPressedThisFrame;
        }
#endif

        if (togglePanel) OnPanelButton();
        if (reconnect)
        {
            if (client.IsReady) client.Disconnect("Disconnected; click right stick to reconnect");
            else
            {
                if (client.Status == "Connecting" || client.Status == "Waiting for scene")
                    client.Disconnect("Retry requested");
                Connect();
            }
        }

        Transform taskAim = Application.isEditor ? rig.centerEyeAnchor : rig.leftControllerAnchor;
        bool taskTracked = taskAim != null && LeftControllerTracked &&
            (taskPanelPinned || tracked);
        Ray taskRay = taskTracked ? new Ray(taskAim.position, taskAim.forward) : default;
        bool taskPress = OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger, OVRInput.Controller.LTouch);
        bool taskHold = OVRInput.Get(OVRInput.Button.PrimaryIndexTrigger, OVRInput.Controller.LTouch);
#if ENABLE_INPUT_SYSTEM
        if (Application.isEditor && Mouse.current != null)
        {
            taskPress |= Mouse.current.leftButton.wasPressedThisFrame;
            taskHold |= Mouse.current.leftButton.isPressed;
        }
#endif
        RouteTaskPointer(taskRay, taskTracked, taskPress, taskHold);
    }

    private void LateUpdate()
    {
        // Run after the reporter's LateUpdate so a newly invalid sample is hidden
        // before rendering, even when no manipulation input arrives this frame.
        ApplySpatialSafety();
        if (station != null)
        {
            RefreshTargets();
            var clip = TrackingReady && telemetry && telemetry.trackingFrame ? station.ActiveTwin(telemetry.WorldId) : null;
            if (clip == null) predictedArm?.Hide();
            else
            {
                if (predictedArm == null) predictedArm = new QuestTwinMesh(transform);
                predictedArm.Draw(clip, Time.realtimeSinceStartupAsDouble);
            }
            SampleView();
        }
        if (controlPanel == null || rig == null) return;
        controlPanel.Follow(rig.rightControllerAnchor, rig.centerEyeAnchor, statusPanelOffset, statusPanelScale);
        FollowTaskPanel();
    }

    private void RefreshTargets()
    {
        var targets = station.Targets(out string world);
        if (targets == null || !TrackingReady || telemetry == null || !telemetry.trackingFrame ||
            world != telemetry.WorldId)
        {
            if (lastTargets != null) HideTargets();
            return;
        }
        bool preview = station.Preview;
        if (preview != showingPreview) HideTargets();
        showingPreview = preview;
        // Check tracking and expiry every display frame. Reposition preview meshes
        // only on a new report. Formal labels continue to face the viewer.
        if (preview && lastTargets == targets) return;
        var pool = preview ? previewTargets : stackTargets;
        int count = Math.Min(targets.Length, pool.Length);
        for (int i = 0; i < count; i++)
        {
            var target = targets[i];
            if (target == null)
            {
                if (pool[i] != null) pool[i].Hide();
                continue;
            }
            if (lastTargets != targets && (pool[i] == null || pool[i].Site != target.site))
            {
                // The same PC handle can arrive in a different order after occlusion.
                for (int j = i + 1; j < pool.Length; j++)
                {
                    if (pool[j] == null || pool[j].Site != target.site) continue;
                    (pool[i], pool[j]) = (pool[j], pool[i]);
                    break;
                }
            }
            if (pool[i] == null)
                pool[i] = preview ? QuestTrackMarker.CreatePreview(transform) : QuestTrackMarker.Create(transform);
            pool[i].RefreshStackTarget(target, world, true, telemetry);
        }
        if (lastTargets != targets)
            for (int i = count; i < pool.Length; i++) if (pool[i] != null) pool[i].Hide();
        lastTargets = targets;
        visibleRange = count;
    }

    private void SampleView()
    {
        double now = Time.realtimeSinceStartupAsDouble;
        if (sampleStart <= 0) { sampleStart = previousFrame = now; return; }
        maxFrameGap = Math.Max(maxFrameGap, now - previousFrame);
        previousFrame = now;
        frames++;
        double elapsed = now - sampleStart;
        if (elapsed < 5) return;
        Debug.Log($"[Stack9 view] connected={client.IsReady} fps={frames / elapsed:F1} max_frame_ms={1000 * maxFrameGap:F1} " +
            $"reports_hz={reports / elapsed:F1} max_report_gap_ms={1000 * maxReportGap:F1} targets={visibleRange}");
        sampleStart = now;
        frames = reports = 0;
        maxFrameGap = maxReportGap = 0;
    }

    private void FollowTaskPanel()
    {
        if (taskPanelPinned || taskPanel == null || controlPanel == null) return;
        taskPanel.transform.SetPositionAndRotation(controlPanel.transform.position, controlPanel.transform.rotation);
        taskPanel.transform.localScale = controlPanel.transform.localScale * TaskPanelRelativeScale;
    }

    private void DockTaskPanel()
    {
        draggingTaskPanel = false;
        SetTitleFocus(false);
        if (!taskPanelPinned || taskPanel == null || controlPanel == null) return;
        taskPanelPinned = false;
        taskPanel.transform.SetParent(controlPanel.transform.parent, false);
        FollowTaskPanel();
    }

    private void RouteTaskPointer(Ray ray, bool tracked, bool pressed, bool heldTrigger)
    {
        bool active = tracked && taskPanel != null && station != null;
        if (pointer != null) pointer.enabled = active;
        if (!active)
        {
            draggingTaskPanel = false;
            station?.CancelInput();
            SetTitleFocus(false);
            return;
        }
        float beamLength = 1.5f;
        if (draggingTaskPanel)
        {
            draggingTaskPanel = heldTrigger;
            if (heldTrigger) taskPanel.transform.position = ray.GetPoint(titleRayDistance) + titleGrabOffset;
            beamLength = titleRayDistance;
            SetTitleFocus(heldTrigger);
        }
        else if (!compact && TryHitTaskTitle(ray, out float distance))
        {
            SetTitleFocus(true);
            beamLength = distance;
            if (pressed)
            {
                station.CancelInput();
                titleRayDistance = distance;
                titleGrabOffset = taskPanel.transform.position - ray.GetPoint(distance);
                // Preserve the exact struck point and orientation when detaching from the controller.
                taskPanel.transform.SetParent(transform, true);
                taskPanelPinned = draggingTaskPanel = true;
            }
        }
        else
        {
            SetTitleFocus(false);
            beamLength = station.Point(ray, pressed, heldTrigger, SetCompact);
        }
        if (pointer != null)
        {
            pointer.SetPosition(0, ray.origin);
            pointer.SetPosition(1, ray.GetPoint(beamLength));
        }
    }

    private bool TryHitTaskTitle(Ray ray, out float distance)
    {
        Transform panel = taskPanel.transform;
        var plane = new Plane(panel.forward, panel.TransformPoint(new Vector3(0, 0, -.014f)));
        if (!plane.Raycast(ray, out distance) || distance > 5 || Vector3.Dot(ray.direction, panel.forward) <= 0)
            return false;
        Vector3 local = panel.InverseTransformPoint(ray.GetPoint(distance));
        return Mathf.Abs(local.x) <= .39f && local.x < .18f && local.y >= .242f && local.y <= .299f;
    }

    private void SetTitleFocus(bool focused) => station?.FocusTitle(focused);

    private void SetCompact(bool value)
    {
        compact = value;
        draggingTaskPanel = false;
        SetTitleFocus(false);
        station?.SetCompact(value);
    }

    private void OnPanelButton()
    {
        SetCompact(!compact);
        DockTaskPanel();
    }

    private async Task<SceneMessage> SendCommand(SceneCommand command)
    {
        SpatialCommandContext context = CaptureSpatialContext();
        SceneMessage response = await client.Command(command);
        EnsureSpatialContext(context);
        return response;
    }

    private bool TrackingReady => Application.isEditor ||
        (telemetry != null && telemetry.TrackingReady && !telemetry.TrackingOriginUnreliable);

    private long CurrentTrackingRevision => Application.isEditor ? 0 :
        (telemetry != null ? telemetry.TrackingRevision : 0);

    private bool RegistrationValid => Application.isEditor ||
        (registration != null && registration.Status == RegistrationStatus.Valid);

    private bool SpatialReady => TrackingReady && RegistrationValid;

    private void ApplySpatialSafety()
    {
        if (Application.isEditor) return;
        bool originUnreliable = telemetry != null && telemetry.TrackingOriginUnreliable;
        if (originUnreliable && registration != null &&
            (!originFaultLatched || registration.Status == RegistrationStatus.Valid ||
             (contextObserved && registration.Revision != observedRegistrationRevision)))
            registration.Invalidate("Tracking origin unreliable; re-register this local world");
        originFaultLatched = originUnreliable;

        bool ready = SpatialReady;
        long registrationRevision = registration != null ? registration.Revision : -1;
        observedRegistrationRevision = registrationRevision;
        contextObserved = true;
        if (sceneView != null && sceneView.sharedRoot != null && sceneView.sharedRoot.gameObject.activeSelf != ready)
            sceneView.sharedRoot.gameObject.SetActive(ready);
    }

    private void EnsureSpatialReady()
    {
        ApplySpatialSafety();
        if (!SpatialReady)
            throw new InvalidOperationException("Fresh tracking and valid registration required; pose collection remains available");
        if (client == null || !client.IsReady)
            throw new InvalidOperationException("Connect before manipulating shared objects");
    }

    private SpatialCommandContext CaptureSpatialContext()
    {
        EnsureSpatialReady();
        var context = new SpatialCommandContext {
            connection = connectionGeneration,
            tracking = CurrentTrackingRevision,
            registration = registration != null ? registration.Revision : 0
        };
        EnsureSpatialContext(context);
        return context;
    }

    private void EnsureSpatialContext(SpatialCommandContext context)
    {
        ApplySpatialSafety();
        if (context.connection != connectionGeneration || client == null || !client.IsReady)
            throw new InvalidOperationException("Connection changed during the operation; reconnect to resync");
        if (!SpatialReady || context.tracking != CurrentTrackingRevision ||
            context.registration != (registration != null ? registration.Revision : 0))
        {
            client.Disconnect("Spatial context changed during operation; reconnect to resync");
            throw new InvalidOperationException("Tracking or registration changed during the operation");
        }
    }

    private Pose ComputeGrabOffset(SharedObjectState state, Pose manipulationPose)
    {
        var mapping = sceneView.sharedRoot.GetComponent<SharedSpaceRoot>();
        if (mapping == null || !mapping.TryMapLocalToGlobal(Pose.identity, out Pose globalFromLocal))
            throw new InvalidOperationException("Valid registration required");
        // Read the authoritative state through the current registration. The
        // visual root may not yet have applied that registration in LateUpdate.
        Pose objectLocal = SpatialConversion.Compose(SpatialConversion.Inverse(globalFromLocal), state.pose.ToUnity());
        return SpatialConversion.Compose(SpatialConversion.Inverse(manipulationPose), objectLocal);
    }

}
