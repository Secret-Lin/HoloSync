using System;
using System.Collections.Generic;
using System.Reflection;
using Meta.XR.EnvironmentDepth;
using Unity.XR.CoreUtils.Collections;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;

public static class QuestMeasuredDepthCheck
{
    private const BindingFlags InstanceMembers = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
    private const string TextureName = "_EnvironmentDepthTexture";
    private const string MatricesName = "_EnvironmentDepthReprojectionMatrices";
    private const string ParamsName = "_EnvironmentDepthZBufferParams";
    private const int Width = 16, Height = 8, Eye = 1;
    private const long FirstStamp = 97_543_210_987_654L;
    private const XROcclusionFrameProperties All = XROcclusionFrameProperties.Timestamp |
        XROcclusionFrameProperties.NearFarPlanes | XROcclusionFrameProperties.Poses | XROcclusionFrameProperties.Fovs;
    private static readonly Pose Left = new(new Vector3(-.04f, .10f, .03f), Quaternion.Euler(3, -12, 5));
    private static readonly Pose Right = new(new Vector3(.04f, .11f, .02f), Quaternion.Euler(-4, 17, 3));

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException("Quest measured depth: " + message);
    }

    // AR Foundation constructs these event arguments internally. Supply exactly the fields
    // its real frameReceived event supplies, including the per-frame availability mask.
    private static AROcclusionFrameEventArgs Frame(Texture texture, long timestamp,
        XROcclusionFrameProperties properties = All, Pose? rightEye = null, float farZ = 4.0f)
    {
        object args = new AROcclusionFrameEventArgs();
        void Set(string name, object value) => typeof(AROcclusionFrameEventArgs)
            .GetProperty(name, InstanceMembers).SetValue(args, value);
        Set("properties", properties);
        Set("timestamp", timestamp);
        Set("externalTextures", new ReadOnlyList<ARExternalTexture>(new List<ARExternalTexture> {
            new ARExternalTexture(Texture2D.whiteTexture, Shader.PropertyToID("_UnrelatedTexture")),
            new ARExternalTexture(texture, Shader.PropertyToID(TextureName)) }));
        Set("poses", new ReadOnlyList<Pose>(new List<Pose> { Left, rightEye ?? Right }));
        Set("fovs", new ReadOnlyList<XRFov>(new List<XRFov> {
            new XRFov(-.62f, .65f, .67f, -.58f), new XRFov(-.53f, .77f, .63f, -.71f) }));
        Set("nearFarPlanes", new XRNearFarPlanes(.10f, farZ));
        return (AROcclusionFrameEventArgs)args;
    }

    private static RenderTexture EyeTexture(float leftValue, float rightValue)
    {
        var texture = new RenderTexture(Width, Height, 0, RenderTextureFormat.RFloat, RenderTextureReadWrite.Linear)
        {
            dimension = TextureDimension.Tex2DArray,
            volumeDepth = 2,
            filterMode = FilterMode.Point
        };
        Require(texture.Create(), "cannot allocate stereo test texture");
        var oldTarget = RenderTexture.active;
        try
        {
            for (int eye = 0; eye < 2; eye++)
            {
                Graphics.SetRenderTarget(texture, 0, CubemapFace.Unknown, eye);
                GL.Clear(false, true, new Color(eye == 0 ? leftValue : rightValue, 0, 0, 1));
            }
        }
        finally { RenderTexture.active = oldTarget; }
        return texture;
    }

    public static void Run()
    {
        Require(SystemInfo.supportsAsyncGPUReadback && SystemInfo.supportsComputeShaders,
            "run the editor in batch mode with a graphics device");
        var root = new GameObject("Synthetic Quest depth events");
        root.SetActive(false);
        var provider = root.AddComponent<QuestDepthMapProviderOpenXR>();
        var sdkSettings = root.AddComponent<EnvironmentDepthManager>();
        sdkSettings.OcclusionShadersMode = OcclusionShadersMode.HardOcclusion;
        root.transform.SetPositionAndRotation(new Vector3(.26f, -.08f, .31f), Quaternion.Euler(6, 39, -2));
        sdkSettings.CustomTrackingSpace = root.transform;
        var shader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/DepthToU16_SdkAlignmentSafe.compute");
        Require(shader != null, "production depth compute shader missing");
        var providerType = typeof(QuestDepthMapProviderOpenXR);
        var consume = providerType.GetMethod("ConsumeTaskDepth", InstanceMembers);
        Require(consume != null, "missing AR frame consumer");
        void Set(string name, object value) => providerType.GetField(name, InstanceMembers).SetValue(provider, value);
        void Deliver(AROcclusionFrameEventArgs args, uint version = 2) => consume.Invoke(provider, new object[] { args, version });
        var a = EyeTexture(.125f, .75f);
        var b = EyeTexture(.25f, .50f);
        try
        {
            Set("environmentDepthManager", sdkSettings);
            Set("depthToU16Shader", shader);
            Set("kernel", shader.FindKernel("CSMain"));
            Set("eyeIndex", Eye);
            provider.TaskCameraMode = true;
            provider.TaskCameraStreaming = true;
            void CheckSample(RenderTexture source, long ns, float expectedRaw, Pose expectedPose)
            {
                AsyncGPUReadback.WaitAllRequests();
                Require(provider.TryGetLatestDepth(out var depth), "qualified frame unavailable: " + provider.TaskDepthStatus);
                Require(depth.captureXrTimeNs == ns && depth.eyeIndex == Eye, "wrong exposure or eye on GPU readback");
                Require(depth.width == Width && depth.height == Height && depth.depthBytes.Length == Width * Height * 2,
                    "readback dimensions or byte count do not match the single event");
                for (int i = 0; i < depth.depthBytes.Length; i += 2)
                {
                    int raw = depth.depthBytes[i] | (depth.depthBytes[i + 1] << 8);
                    Require(Math.Abs(raw - expectedRaw * 65535) < 2, "readback sampled the wrong stereo texture layer or exposure");
                }
                Require((depth.depthPosition - expectedPose.position).sqrMagnitude < 1e-8f &&
                    Mathf.Abs(Quaternion.Dot(depth.depthRotation, expectedPose.rotation)) > .99999f,
                    "transport used a different eye pose from the supplied event");
                Require(Shader.GetGlobalTexture(TextureName) == source, "display sampled a different texture from the stream");
                Require(Shader.IsKeywordEnabled(EnvironmentDepthManager.HardOcclusionKeyword), "saved scene's hard occlusion unavailable");
                var matrices = Shader.GetGlobalMatrixArray(MatricesName);
                Require(matrices != null && matrices.Length == 2 && matrices[0] != matrices[1] &&
                    matrices[Eye] == depth.reprojectionMatrix, "display and transport used different stereo calibration");
                Require(Shader.GetGlobalVector(ParamsName) == depth.zBufferParams &&
                    Mathf.Abs(depth.zBufferParams.x) > .1f, "shared depth linearization is invalid");
                // A world point on the right-hand ray of this eye must land on its clip-space edge.
                Vector3 edge = root.transform.TransformPoint(expectedPose.position +
                    expectedPose.rotation * new Vector3(Mathf.Tan(.77f), 0, 1));
                Vector4 clip = depth.reprojectionMatrix * new Vector4(edge.x, edge.y, edge.z, 1);
                Require(clip.w > 0 && Mathf.Abs(clip.x / clip.w - 1) < 1e-4f, "right-eye reprojection used a foreign pose or FOV");
            }
            Deliver(Frame(a, FirstStamp));
            CheckSample(a, FirstStamp, .75f, Right);
            var beginRender = providerType.GetMethod("BeginTaskRender", InstanceMembers);
            Require(beginRender != null, "missing render iteration boundary");
            beginRender.Invoke(provider, null); // AR Foundation emits no frame event after a failed acquisition.
            Require(Shader.GetGlobalTexture(TextureName) == null &&
                !Shader.IsKeywordEnabled(EnvironmentDepthManager.HardOcclusionKeyword), "released swapchain image visible in the next render iteration");
            Require(provider.TryGetLatestDepth(out var copied) && copied.captureXrTimeNs == FirstStamp,
                "render iteration boundary changed the completed CPU copy");
            var moved = new Pose(Right.position + new Vector3(.07f, -.13f, .18f), Quaternion.Euler(11, -22, 7));
            Deliver(Frame(b, FirstStamp + 33_333_333, rightEye: moved, farZ: 0));
            CheckSample(b, FirstStamp + 33_333_333, .50f, moved);
            Require(provider.TryGetLatestDepth(out var infinite) && infinite.farZ == 0 &&
                infinite.zBufferParams == new Vector4(-.2f, -1, 0, 0), "farZ=0 lost its unbounded-depth linearization");

            Deliver(Frame(a, FirstStamp + 66_666_666, All & ~XROcclusionFrameProperties.Timestamp));
            AsyncGPUReadback.WaitAllRequests();
            Require(!provider.TryGetLatestDepth(out _), "missing capture time reused a measured frame");
            Deliver(Frame(a, FirstStamp + 99_999_999), 1);
            AsyncGPUReadback.WaitAllRequests();
            Require(!provider.TryGetLatestDepth(out _), "v1 predicted display time accepted as measured capture time");

            Deliver(Frame(a, FirstStamp + 133_333_332));
            provider.TaskCameraStreaming = false;
            AsyncGPUReadback.WaitAllRequests();
            Require(!provider.TryGetLatestDepth(out _), "readback completed into a closed stream");
            provider.TaskCameraStreaming = true;
            Require(!provider.TryGetLatestDepth(out _), "reopening inherited the old stream's frame");
            Deliver(Frame(b, FirstStamp + 166_666_665));
            CheckSample(b, FirstStamp + 166_666_665, .50f, Right);
        }
        finally
        {
            provider.TaskCameraStreaming = false;
            AsyncGPUReadback.WaitAllRequests();
            providerType.GetMethod("ReleaseBuffer", InstanceMembers)?.Invoke(provider, null);
            Shader.SetGlobalTexture(TextureName, null);
            Shader.DisableKeyword(EnvironmentDepthManager.HardOcclusionKeyword);
            UnityEngine.Object.DestroyImmediate(root);
            UnityEngine.Object.DestroyImmediate(a);
            UnityEngine.Object.DestroyImmediate(b);
        }
        Debug.Log("PASS: synthetic Quest stereo depth events exercised the real compute shader, same-frame display and transport, farZ=0, expired swapchain cleanup, native timestamp rejection, and stream rollover.");
    }

    public static void RunBatch()
    {
        try { Run(); EditorApplication.Exit(0); }
        catch (Exception error) { Debug.LogException(error); EditorApplication.Exit(1); }
    }
}
