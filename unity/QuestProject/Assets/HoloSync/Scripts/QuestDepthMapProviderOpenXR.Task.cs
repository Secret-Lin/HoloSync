using Meta.XR.EnvironmentDepth;
using UnityEngine;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.OpenXR;

public partial class QuestDepthMapProviderOpenXR
{
    private static readonly int RawDepthTexture = Shader.PropertyToID("_EnvironmentDepthTexture");
    private readonly Matrix4x4[] displayProjections = new Matrix4x4[2];
    private AROcclusionManager taskOcclusionManager;
    private OVRCameraRig cameraRig;
    private bool ownsTaskDepth, createdOcclusionManager, restoreSdkManager, restoreArManager;
    private bool taskMode, taskStreaming;
    private int captureGeneration;
    private long lastTaskDepthXrTimeNs;

    public bool TaskCameraMode
    {
        get => taskMode;
        set
        {
            if (taskMode == value) return;
            taskMode = value;
            InvalidateDepthFrame();
        }
    }

    public bool TaskCameraStreaming
    {
        get => taskStreaming;
        set
        {
            if (taskStreaming == value) return;
            taskStreaming = value;
            InvalidateDepthFrame();
        }
    }

    public void InvalidateDepthFrame()
    {
        captureGeneration++;
        HasFrame = false;
        LatestFrame = null;
        lastTaskDepthXrTimeNs = 0;
        TaskDepthStatus = "waiting_for_new_frame";
    }

    private void EnsureTaskOwner()
    {
        if (environmentDepthManager == null) { TaskDepthStatus = "manager_missing"; return; }
        // The shipped scene uses hard occlusion with no mesh masks or hand removal. Keep
        // the SDK renderer in charge if a different scene needs its optional effects.
        if (environmentDepthManager.OcclusionShadersMode == OcclusionShadersMode.SoftOcclusion ||
            environmentDepthManager.RemoveHands || environmentDepthManager.MaskMeshFilters?.Count > 0)
        {
            ReleaseTaskOwner();
            TaskDepthStatus = "sdk_occlusion_effect";
            return;
        }
#if UNITY_ANDROID && !UNITY_EDITOR
        if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(OVRPermissionsRequester.ScenePermission))
        {
            ReleaseTaskOwner();
            TaskDepthStatus = "scene_permission";
            return;
        }
#endif
        if (ownsTaskDepth) return;
        if (!EnvironmentDepthManager.IsSupported) { TaskDepthStatus = "unsupported"; return; }
        var camera = viewerCamera != null ? viewerCamera : Camera.main;
        if (camera == null) { TaskDepthStatus = "camera_missing"; return; }
        cameraRig = camera.GetComponentInParent<OVRCameraRig>();
        if (cameraRig == null) cameraRig = FindAnyObjectByType<OVRCameraRig>();
        // Disabling Meta unregisters its before-render callback and stops its provider.
        // Only then may AR Foundation start the same OpenXR subsystem.
        restoreSdkManager = environmentDepthManager.enabled;
        environmentDepthManager.enabled = false;
        taskOcclusionManager = camera.GetComponent<AROcclusionManager>();
        restoreArManager = taskOcclusionManager != null && taskOcclusionManager.enabled;
        if (taskOcclusionManager == null)
        {
            taskOcclusionManager = camera.gameObject.AddComponent<AROcclusionManager>();
            createdOcclusionManager = true;
        }
        ownsTaskDepth = true;
        Application.onBeforeRender += BeginTaskRender;
        taskOcclusionManager.frameReceived += OnTaskFrameReceived;
        taskOcclusionManager.enabled = true;
        TaskDepthStatus = "waiting_for_texture";
    }

    private void ReleaseTaskOwner()
    {
        if (!ownsTaskDepth) return;
        ownsTaskDepth = false;
        Application.onBeforeRender -= BeginTaskRender;
        InvalidateDepthFrame();
        if (taskOcclusionManager != null)
        {
            taskOcclusionManager.frameReceived -= OnTaskFrameReceived;
            if (!restoreArManager) taskOcclusionManager.enabled = false;
        }
        ClearTaskDisplay();
        if (restoreSdkManager && !restoreArManager && environmentDepthManager != null) environmentDepthManager.enabled = true;
    }

    private void OnTaskFrameReceived(AROcclusionFrameEventArgs args)
    {
        ConsumeTaskDepth(args, OpenXRRuntime.GetExtensionVersion("XR_META_environment_depth"));
    }

    // On a missed acquisition, AR Foundation does not emit a frame event. The previous
    // external swapchain image must not be sampled after its xrEndFrame.
    [BeforeRenderOrder(-100)]
    private void BeginTaskRender() => ClearTaskDisplay();

    private void ClearTaskDisplay()
    {
        Shader.SetGlobalTexture(RawDepthTexture, null);
        Shader.DisableKeyword(EnvironmentDepthManager.HardOcclusionKeyword);
    }

    // AROcclusionManager has already obtained the texture, timestamp and stereo geometry
    // with one OpenXR acquire. Its event arrays and external texture belong to this frame.
    private void ConsumeTaskDepth(AROcclusionFrameEventArgs args, uint extensionVersion)
    {
        if (!taskMode || !taskStreaming) return;
        Texture depth = null;
        if (args.externalTextures != null)
        {
            foreach (var candidate in args.externalTextures)
                if (candidate.propertyId == RawDepthTexture) { depth = candidate.texture; break; }
        }
        if (depth == null) { RejectTaskFrame("texture_missing"); return; }
        if (!args.TryGetPoses(out var poses) || poses == null || poses.Count != 2 ||
            !args.TryGetFovs(out var fovs) || fovs == null || fovs.Count != 2 ||
            !args.TryGetNearFarPlanes(out var planes) || !IsFiniteFloat(planes.nearZ) || planes.nearZ <= 0 ||
            (!float.IsPositiveInfinity(planes.farZ) && (!IsFiniteFloat(planes.farZ) || planes.farZ == planes.nearZ)) ||
            eyeIndex < 0 || eyeIndex >= 2)
        {
            RejectTaskFrame("eye_descriptor");
            return;
        }
        Transform space = environmentDepthManager != null ? environmentDepthManager.CustomTrackingSpace : null;
        if (!space && cameraRig) space = cameraRig.trackingSpace;
        var worldToTracking = space ? space.worldToLocalMatrix : Matrix4x4.identity;
        float near = planes.nearZ, far = planes.farZ;
        // OpenXR can encode an infinite far plane with a finite farZ less than nearZ.
        var zParams = float.IsPositiveInfinity(far) || far < near ? new Vector4(-2 * near, -1, 0, 0) :
            new Vector4(-2 * near * far / (far - near), -(far + near) / (far - near), 0, 0);
        var selected = new MetadataSnapshot { sourceWidth = depth.width, sourceHeight = depth.height,
            nearZ = near, farZ = far, minDepth = assumedMinDepthM, maxDepth = assumedMaxDepthM,
            zBufferParams = zParams, fovMode = 1,
            metadataFlags = MetadataFlagDescriptorValid | MetadataFlagReprojectionValid | MetadataFlagZBufferValid };
        for (int eye = 0; eye < 2; eye++)
        {
            var pose = poses[eye];
            var fov = fovs[eye];
            float l = Mathf.Tan(Mathf.Abs(fov.angleLeft)), r = Mathf.Tan(Mathf.Abs(fov.angleRight));
            float t = Mathf.Tan(Mathf.Abs(fov.angleUp)), b = Mathf.Tan(Mathf.Abs(fov.angleDown));
            if (!IsFinite(pose.position) || !IsFinite(pose.rotation) ||
                Mathf.Abs(Quaternion.Dot(pose.rotation, pose.rotation) - 1) > .001f ||
                !IsFinite(new Vector4(l, r, t, b)) || Mathf.Min(Mathf.Min(l, r), Mathf.Min(t, b)) <= 0)
            {
                RejectTaskFrame("eye_descriptor");
                return;
            }
            // Meta depth uses OpenGL NDC and a Z-flipped view in its shader globals.
            Matrix4x4 projection = Matrix4x4.zero;
            projection.m00 = 2 / (l + r); projection.m02 = (r - l) / (r + l);
            projection.m11 = 2 / (t + b); projection.m12 = (t - b) / (t + b);
            projection.m22 = zParams.y; projection.m23 = zParams.x; projection.m32 = -1;
            var view = Matrix4x4.TRS(pose.position, pose.rotation, new Vector3(1, 1, -1)).inverse;
            displayProjections[eye] = projection * view * worldToTracking;
            if (!IsFiniteNonZeroMatrix(displayProjections[eye])) { RejectTaskFrame("reprojection"); return; }
            if (eye != eyeIndex) continue;
            selected.position = pose.position; selected.rotation = pose.rotation;
            selected.fovLeft = l; selected.fovRight = r; selected.fovTop = t; selected.fovDown = b;
            selected.reprojectionMatrix = displayProjections[eye];
        }

        // Rendering continues even when the network is slow or a GPU readback is pending.
        Shader.SetGlobalTexture(RawDepthTexture, depth);
        Shader.SetGlobalMatrixArray(globalReprojectionMatricesName, displayProjections);
        Shader.SetGlobalVector(globalZBufferParamsName, zParams);
        if (environmentDepthManager != null &&
            environmentDepthManager.OcclusionShadersMode == OcclusionShadersMode.HardOcclusion)
            Shader.EnableKeyword(EnvironmentDepthManager.HardOcclusionKeyword);
        else Shader.DisableKeyword(EnvironmentDepthManager.HardOcclusionKeyword);

        if (extensionVersion < 2 || !args.TryGetTimestamp(out long timestamp) || timestamp <= 0)
        {
            InvalidateDepthFrame();
            TaskDepthStatus = extensionVersion == 0 ? "extension_missing" :
                extensionVersion == 1 ? "extension_v1" : "timestamp_missing";
            return;
        }
        if (readbackPending || timestamp <= lastTaskDepthXrTimeNs) return;
        lastTaskDepthXrTimeNs = timestamp;
        selected.createTime = timestamp * 1e-9;
        DispatchDepth(depth, "_EnvironmentDepthTexture", selected, timestamp);
    }

    private void RejectTaskFrame(string reason)
    {
        ClearTaskDisplay();
        InvalidateDepthFrame();
        TaskDepthStatus = reason;
    }
}
