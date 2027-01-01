using System;
using HoloSync;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>Read-only locator for a selected cube in this headset's world or a registered workbench.</summary>
public sealed class QuestTrackMarker : MonoBehaviour
{
    public string Status { get; private set; } = "hidden";

    private TextMesh label;
    private Material lineMaterial, glyphMaterial;
    private Camera viewer;
    private Mesh wire;
    public string Site => lastId;
    private string lastId, lastColor, lastState;

    public static QuestTrackMarker Create(Transform owner, Material lineMaterial) => Create(owner);

    public static QuestTrackMarker Create(Transform owner)
    {
        var root = new GameObject("Selected workbench cube");
        root.transform.SetParent(owner, false);
        var marker = root.AddComponent<QuestTrackMarker>();
        var shader = Resources.Load<Shader>("QuestTrackOverlay");
        if (shader == null || (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null && !shader.isSupported))
        {
            Debug.LogError("[HoloSync marker] QuestTrackOverlay shader unavailable");
            marker.Hide("marker shader unavailable");
            return marker;
        }
        marker.Build(shader);
        marker.Hide();
        return marker;
    }

    // The sensor preview can contain twelve simultaneous cubes. Use one static
    // overlay mesh per cube instead of 17 line renderers and a text atlas each.
    public static QuestTrackMarker CreatePreview(Transform owner)
    {
        var root = new GameObject("Stack9 observation");
        root.transform.SetParent(owner, false);
        var marker = root.AddComponent<QuestTrackMarker>();
        marker.Hide();
        var shader = Resources.Load<Shader>("QuestTrackOverlay");
        if (shader == null || (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null && !shader.isSupported))
        {
            Debug.LogError("[HoloSync marker] QuestTrackOverlay shader unavailable");
            return marker;
        }
        marker.lineMaterial = new Material(shader) { name = "Stack9 observation", renderQueue = 4000 };
        marker.lineMaterial.SetFloat("_LineBorder", 1f);
        root.AddComponent<MeshFilter>().sharedMesh = marker.wire = MakeWire();
        var renderer = root.AddComponent<MeshRenderer>();
        renderer.sharedMaterial = marker.lineMaterial;
        renderer.shadowCastingMode = ShadowCastingMode.Off;
        renderer.receiveShadows = false;
        return marker;
    }

    private static Mesh MakeWire()
    {
        // Two crossing strips per edge, double sided via QuestTrackOverlay.
        // This marks the center only. The wire is not an orientation estimate.
        const float half = .017f, radius = .00125f;
        var vertices = new Vector3[12 * 2 * 4];
        var uv = new Vector2[vertices.Length];
        var triangles = new int[12 * 2 * 6];
        int v = 0, t = 0;
        void Strip(Vector3 a, Vector3 b, Vector3 offset)
        {
            triangles[t++] = v; triangles[t++] = v + 1; triangles[t++] = v + 2;
            triangles[t++] = v; triangles[t++] = v + 2; triangles[t++] = v + 3;
            uv[v] = Vector2.zero; vertices[v++] = a - offset;
            uv[v] = Vector2.right; vertices[v++] = b - offset;
            uv[v] = Vector2.one; vertices[v++] = b + offset;
            uv[v] = Vector2.up; vertices[v++] = a + offset;
        }
        var axes = new[] { Vector3.right, Vector3.up, Vector3.forward };
        for (int i = 0; i < 3; i++)
        for (int j = -1; j <= 1; j += 2)
        for (int k = -1; k <= 1; k += 2)
        {
            var u = axes[(i + 1) % 3];
            var w = axes[(i + 2) % 3];
            var mid = (u * j + w * k) * half;
            var d = axes[i] * half;
            Strip(mid - d, mid + d, u * radius);
            Strip(mid - d, mid + d, w * radius);
        }
        var mesh = new Mesh { name = "Stack9 locator", vertices = vertices, uv = uv, triangles = triangles };
        mesh.UploadMeshData(true);
        return mesh;
    }

    private void Build(Shader shader)
    {
        lineMaterial = new Material(shader) { name = "Track locator lines", renderQueue = 4000 };
        lineMaterial.SetFloat("_LineBorder", 1f);
        // Fixed locator size: this box marks the center, not a measured cube boundary.
        const float half = .03f;
        var corners = new Vector3[8];
        for (int i = 0; i < corners.Length; ++i)
            corners[i] = new Vector3((i & 1) == 0 ? -half : half, (i & 2) == 0 ? -half : half,
                                     (i & 4) == 0 ? -half : half);
        for (int i = 0; i < corners.Length; ++i)
            for (int axis = 1; axis <= 4; axis *= 2)
                if ((i & axis) == 0) AddLine("Locator edge", corners[i], corners[i | axis], .003f);

        var tip = Vector3.up * .039f;
        AddLine("Arrow shaft", Vector3.up * .115f, tip, .0045f);
        AddLine("Arrow head", tip, tip + new Vector3(.018f, .024f, 0), .0045f);
        AddLine("Arrow head", tip, tip + new Vector3(-.018f, .024f, 0), .0045f);
        AddLine("Arrow head", tip, tip + new Vector3(0, .024f, .018f), .0045f);
        AddLine("Arrow head", tip, tip + new Vector3(0, .024f, -.018f), .0045f);

        var labelObject = new GameObject("Track ID");
        labelObject.transform.SetParent(transform, false);
        labelObject.transform.localPosition = Vector3.up * .15f;
        label = labelObject.AddComponent<TextMesh>();
        label.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        label.fontSize = 96;
        label.anchor = TextAnchor.MiddleCenter;
        label.alignment = TextAlignment.Center;
        label.richText = false;
        glyphMaterial = new Material(shader) { name = "Track locator text", renderQueue = 4001,
                                               mainTexture = label.font.material.mainTexture };
        label.GetComponent<Renderer>().sharedMaterial = glyphMaterial;
    }

    private void AddLine(string name, Vector3 start, Vector3 end, float width)
    {
        var go = new GameObject(name);
        go.transform.SetParent(transform, false);
        var line = go.AddComponent<LineRenderer>();
        line.sharedMaterial = lineMaterial;
        line.useWorldSpace = false;
        line.alignment = LineAlignment.View;
        line.startWidth = line.endWidth = width;
        line.numCapVertices = 2;
        line.shadowCastingMode = ShadowCastingMode.Off;
        line.receiveShadows = false;
        line.positionCount = 2;
        line.SetPosition(0, start);
        line.SetPosition(1, end);
    }

    public void Hide() => Hide("hidden");

    private void Hide(string reason)
    {
        Status = reason;
        if (gameObject.activeSelf) gameObject.SetActive(false);
    }

    public void Refresh(ColorSortPanel panel, bool taskVisible, bool trackingReady,
        FileRegistrationProvider registration, PoseTelemetryReporter telemetry)
    {
        var client = panel != null ? panel.Client : null;
        if (!taskVisible) { Hide("task panel closed"); return; }
        if (!client || !client.Connected) { Hide("disconnected"); return; }
        if (!client.Synchronized) { Hide("waiting for task state"); return; }
        if (panel.SelectedTrackId == null) { Hide("select a track"); return; }
        if (label == null) { Hide("marker shader unavailable"); return; }
        if (!trackingReady || telemetry == null || !telemetry.trackingFrame) { Hide("head tracking unavailable"); return; }
        if (string.IsNullOrWhiteSpace(telemetry.WorldId) || string.IsNullOrWhiteSpace(telemetry.DeviceId) ||
            client.Transport.deviceId != telemetry.DeviceId) { Hide("headset identity mismatch"); return; }
        var track = panel.SelectedTrack;
        var reason = GetCenter(client.State, track, Time.realtimeSinceStartupAsDouble, registration, telemetry, out Pose center);
        if (reason != null) { Hide(reason); return; }
        Draw(center, telemetry.trackingFrame, track.object_id, track.color, track.status);
    }

    // Already registered by the PC for this Quest world. Do not apply the
    // optional on-device registration again or reuse this as a pick pose.
    public void RefreshStackTarget(QuestStack9State.Target target, string localWorldId,
        bool trackingReady, PoseTelemetryReporter telemetry)
    {
        if ((label == null && wire == null) || target == null || !ValidPoint(target.position) ||
            !trackingReady || telemetry == null || !telemetry.trackingFrame ||
            string.IsNullOrWhiteSpace(localWorldId) || localWorldId != telemetry.WorldId)
        { Hide("no current Stack9 marker"); return; }
        var p = target.position;
        var center = new Pose(SpatialConversion.ProtocolPosition(new Vector3(p[0], p[1], p[2])), Quaternion.identity);
        if (wire != null)
        {
            lastId = target.site;
            if (lastColor != target.color)
            {
                lastColor = target.color;
                lineMaterial.color = target.color == "red" ? new Color(1f, .36f, .28f) :
                    target.color == "green" ? new Color(.34f, 1f, .52f) : new Color(.28f, .75f, 1f);
            }
            if (transform.position != center.position) transform.position = center.position;
            if (!gameObject.activeSelf) gameObject.SetActive(true);
            return;
        }
        Draw(center, telemetry.trackingFrame, target.site, target.color,
            target.site == "TOP" || target.site == "LOOSE" ? "REVIEW" : target.layer == 1 ? "L1" :
            target.layer == 2 ? "L2" : target.layer == 3 ? "L3" : "SOURCE");
    }

    private void Draw(Pose center, Transform head, string id, string color, string state)
    {
        transform.SetPositionAndRotation(center.position, center.rotation);
        // The text faces its reader; the arrow stays vertical in the observation world.
        var away = label.transform.position - head.position;
        if (away.sqrMagnitude > .000001f) label.transform.rotation = Quaternion.LookRotation(away, head.up);
        if (!gameObject.activeSelf) gameObject.SetActive(true);
        if (id != lastId || color != lastColor || state != lastState)
        {
            lastId = id;
            lastColor = color;
            lastState = state;
            string caption = QuestControlPanel.SingleLine(lastId) + " | " + QuestControlPanel.SingleLine(lastColor)
                             + " | " + QuestControlPanel.SingleLine(lastState);
            ColorSortPanel.Fit(label, caption, .36f, .018f);
            Color tint = lastState == "fail" ? new Color(1f, .30f, .13f) :
                lastState == "SOURCE" ? new Color(.40f, .94f, 1f) : new Color(1f, .86f, .16f);
            lineMaterial.color = glyphMaterial.color = tint;
        }
        // Unity can replace a dynamic font atlas when adding new ID glyphs.
        var atlas = label.font.material.mainTexture;
        if (glyphMaterial.mainTexture != atlas) glyphMaterial.mainTexture = atlas;
        if (viewer == null || viewer.transform != head) viewer = head.GetComponent<Camera>();
        Status = ViewStatus(viewer, center.position);
    }

    private static string ViewStatus(Camera camera, Vector3 center)
    {
        if (camera == null || !camera.isActiveAndEnabled) return "camera unavailable";
        if (camera.transform.InverseTransformPoint(center).z <= 0) return "behind headset";
        if (camera.stereoEnabled)
        {
            bool left = InViewport(camera, center, Camera.MonoOrStereoscopicEye.Left);
            bool right = InViewport(camera, center, Camera.MonoOrStereoscopicEye.Right);
            return left || right ? "in view" : "out of view";
        }
        return InViewport(camera, center, Camera.MonoOrStereoscopicEye.Mono) ? "in view" : "out of view";
    }

    private static bool InViewport(Camera camera, Vector3 center, Camera.MonoOrStereoscopicEye eye)
    {
        var p = camera.WorldToViewportPoint(center, eye);
        return p.z >= camera.nearClipPlane && p.z <= camera.farClipPlane &&
               p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1;
    }

    private static bool ValidPoint(float[] point) => point != null && point.Length == 3 &&
        Mathf.Abs(point[0]) <= 20f && Mathf.Abs(point[1]) <= 20f && Mathf.Abs(point[2]) <= 20f;

    private static string GetCenter(ColorSortState state, ColorSortTrack track, double now,
        FileRegistrationProvider registration, PoseTelemetryReporter telemetry, out Pose center)
    {
        center = default;
        if (!state.Fresh(now)) return "scene expired";
        if (track == null || string.IsNullOrWhiteSpace(track.object_id)) return "track lost";
        if (!(track.quality > 0 && track.quality <= 1) || !ValidPoint(track.position)) return "invalid track";
        var snapshot = state.Snapshot;
        var world = snapshot.world_context;
        if (world == null || world.units != "m" || world.coordinate_convention != "right_handed_y_up")
            return "world frame invalid";
        double elapsed = Math.Max(now - state.ReceivedAt, state.Age(now) - snapshot.scene_age_s);
        if (!TrackingSampleHealth.Finite(track.observation_age_s) || track.observation_age_s < 0 ||
            track.observation_age_s + elapsed > snapshot.fusion_audit.scene_max_age_s ||
            !TrackingSampleHealth.Finite(track.last_seen) || track.last_seen <= 0 || track.last_seen > snapshot.observed_at_s + .00001 ||
            state.Age(now) + snapshot.observed_at_s - track.last_seen > snapshot.fusion_audit.scene_max_age_s)
            return "track expired";
        if (world.mode == "headset_local")
        {
            if (snapshot.frame_id != "headset_local_world" || world.frame_id != snapshot.frame_id ||
                !world.tracking_valid || world.device_id != telemetry.DeviceId || world.local_world_id != telemetry.WorldId ||
                world.sensor_world_revision != QuestCameraBinaryTcpStreamer.SensorWorldRevision)
                return "wrong headset world";
            var point = track.position;
            center = new Pose(SpatialConversion.ProtocolPosition(new Vector3(point[0], point[1], point[2])), Quaternion.identity);
            return null;
        }
        if (world.mode != "ots" || snapshot.frame_id != "workcell_z_up" || world.frame_id != "ots_world" ||
            !world.transform_available || string.IsNullOrWhiteSpace(world.calibration_id) || !ValidPoint(track.world_position) ||
            registration == null || registration.Status != RegistrationStatus.Valid || registration.allowSynthetic ||
            registration.expectedDeviceId != telemetry.DeviceId || registration.expectedWorldId != telemetry.WorldId ||
            registration.expectedPoseFrameId != "unity_center_eye")
            return "OTS registration invalid";
        var p = track.world_position;
        var localFromOts = SpatialConversion.Inverse(registration.GlobalFromLocal);
        center = new Pose(localFromOts.position + localFromOts.rotation *
            SpatialConversion.ProtocolPosition(new Vector3(p[0], p[1], p[2])), localFromOts.rotation);
        return null;
    }

    private void OnDestroy()
    {
        if (Application.isPlaying)
        {
            if (wire) Destroy(wire);
            if (lineMaterial) Destroy(lineMaterial);
            if (glyphMaterial) Destroy(glyphMaterial);
        }
        else
        {
            if (wire) DestroyImmediate(wire);
            if (lineMaterial) DestroyImmediate(lineMaterial);
            if (glyphMaterial) DestroyImmediate(glyphMaterial);
        }
    }
}
