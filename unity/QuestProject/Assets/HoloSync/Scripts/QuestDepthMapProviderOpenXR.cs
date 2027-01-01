using System;
using System.Reflection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;
using Meta.XR.EnvironmentDepth;

/// <summary>
/// Reads one eye of Meta Environment Depth and exposes a transport-ready frame.
///
/// Important changes from the earlier provider:
/// 1. Output follows the source depth texture size by default (normally 320x320).
///    It no longer silently stretches a square source into 320x240.
/// 2. The recommended output is raw depth-buffer UNORM16, not guessed millimetres.
/// 3. The exact SDK reprojection matrix and Z-buffer parameters are captured at dispatch time.
/// 4. Internal per-eye frame descriptors are read by reflection when available.
///    Alignment does not depend on reflection because the SDK reprojection matrix is also sent.
/// </summary>
public partial class QuestDepthMapProviderOpenXR : MonoBehaviour
{
    public const int DepthFormatUInt16MillimetresLE = 1;
    public const int DepthFormatRawUNorm16LE = 3;

    public const int MetadataFlagDescriptorValid = 1 << 0;
    public const int MetadataFlagReprojectionValid = 1 << 1;
    public const int MetadataFlagZBufferValid = 1 << 2;
    public const int MetadataFlagSourceSizedOutput = 1 << 3;
    public const int MetadataFlagPoseFallback = 1 << 4;

    [Header("Meta Environment Depth")]
    [SerializeField] private EnvironmentDepthManager environmentDepthManager;

    [Tooltip("Normally use the raw texture for SDK reprojection.")]
    [SerializeField] private string globalDepthTextureName = "_EnvironmentDepthTexture";

    [Tooltip("SDK world/tracking -> depth clip matrices, one per eye.")]
    [SerializeField]
    private string globalReprojectionMatricesName =
        "_EnvironmentDepthReprojectionMatrices";

    [Tooltip("SDK depth linearisation parameters.")]
    [SerializeField]
    private string globalZBufferParamsName =
        "_EnvironmentDepthZBufferParams";

    [Header("Depth Output")]
    [SerializeField] private bool useSourceTextureResolution = true;

    [Tooltip("Only used when Use Source Texture Resolution is disabled.")]
    [SerializeField] private int outputWidth = 320;

    [Tooltip("Only used when Use Source Texture Resolution is disabled.")]
    [SerializeField] private int outputHeight = 320;

    [SerializeField, Range(0, 1)] private int eyeIndex = 0;
    public int EyeIndex => eyeIndex;

    [Header("Encoding")]
    [SerializeField] private ComputeShader depthToU16Shader;

    public enum OutputEncoding
    {
        RawDepthUNorm16 = 0,
        LegacyMetricMillimetres = 1,
    }

    [SerializeField]
    private OutputEncoding outputEncoding =
        OutputEncoding.RawDepthUNorm16;

    [Tooltip("Legacy metric mode only: 0=sample is metres, 1=linear min/max map.")]
    [SerializeField] private int depthInputMode = 0;

    [SerializeField] private float assumedMinDepthM = 0.2f;
    [SerializeField] private float assumedMaxDepthM = 8.0f;

    [Header("Fallback / Diagnostics")]
    [Tooltip("Used only if an exact frame descriptor cannot be read. " +
             "The SDK reprojection matrix remains the preferred alignment source.")]
    [SerializeField] private Camera viewerCamera;

    [SerializeField] private int logEveryNFrames = 120;

    public bool HasFrame { get; private set; }
    public DepthFrame LatestFrame { get; private set; }

    private ComputeBuffer depthU16Buffer;
    private int bufferWidth;
    private int bufferHeight;
    private int kernel;
    private bool readbackPending;
    private ulong producedFrameCount;

    private bool loggedUnsupported;
    private bool loggedWaiting;
    private bool loggedNoTexture;
    private bool loggedReady;
    private bool loggedDescriptorReflectionFailure;

    private FieldInfo frameDescriptorsField;
    public string TaskDepthStatus { get; private set; } = "waiting_for_new_frame";

    [Serializable]
    public class DepthFrame
    {
        public long captureXrTimeNs;
        public int width;
        public int height;
        public int sourceWidth;
        public int sourceHeight;

        // Format 3: raw OpenXR/Meta depth-buffer value encoded as UNORM16.
        // Format 1: legacy uint16 little-endian millimetres.
        public int format;
        public byte[] depthBytes;

        public int eyeIndex;
        public int metadataFlags;
        public int fovMode; // 0=angles, 1=tangent magnitudes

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

        public double createTime;
        public double predictedDisplayTime;

        // SDK matrix mapping Unity tracking/world coordinates to depth clip coordinates.
        public Matrix4x4 reprojectionMatrix;

        // Used by Meta shaders to convert raw depth to linear metric depth.
        public Vector4 zBufferParams;
    }

    private struct MetadataSnapshot
    {
        public int sourceWidth;
        public int sourceHeight;
        public int metadataFlags;
        public int fovMode;

        public float minDepth;
        public float maxDepth;
        public float nearZ;
        public float farZ;

        public Vector3 position;
        public Quaternion rotation;

        public float fovLeft;
        public float fovRight;
        public float fovTop;
        public float fovDown;

        public double createTime;
        public double predictedDisplayTime;

        public Matrix4x4 reprojectionMatrix;
        public Vector4 zBufferParams;
    }

    private void Awake()
    {
        if (environmentDepthManager == null)
            environmentDepthManager = FindObjectOfType<EnvironmentDepthManager>();

        if (viewerCamera == null)
            viewerCamera = Camera.main;

        if (depthToU16Shader == null)
        {
            TaskDepthStatus = "shader_missing";
            Debug.LogError("[DepthOpenXR] DepthToU16_SdkAlignmentSafe is not assigned.");
            enabled = false;
            return;
        }

        kernel = depthToU16Shader.FindKernel("CSMain");
        FindDescriptorField();
    }

    private void OnEnable()
    {
        if (environmentDepthManager != null)
            environmentDepthManager.enabled = true;
    }

    private void OnDisable()
    {
        ReleaseTaskOwner();
        InvalidateDepthFrame();
    }

    private void OnDestroy()
    {
        ReleaseBuffer();
        if (createdOcclusionManager && taskOcclusionManager != null) Destroy(taskOcclusionManager);
    }

    private void ReleaseBuffer()
    {
        depthU16Buffer?.Release();
        depthU16Buffer = null;
        bufferWidth = 0;
        bufferHeight = 0;
    }

    private void EnsureBuffer(int width, int height)
    {
        if (depthU16Buffer != null &&
            bufferWidth == width &&
            bufferHeight == height)
        {
            return;
        }

        ReleaseBuffer();

        bufferWidth = width;
        bufferHeight = height;
        depthU16Buffer = new ComputeBuffer(width * height, sizeof(uint));
    }

    private void LateUpdate()
    {
        if (TaskCameraMode && TaskCameraStreaming) EnsureTaskOwner();
        else
        {
            ReleaseTaskOwner();
            if (!TaskCameraMode) ReadDepth();
        }
    }

    private void ReadDepth()
    {
        if (readbackPending)
            return;

        if (environmentDepthManager == null)
        {
            TaskDepthStatus = "manager_missing";
            if (!loggedUnsupported)
            {
                Debug.LogError("[DepthOpenXR] EnvironmentDepthManager not found.");
                loggedUnsupported = true;
            }
            return;
        }

        if (!EnvironmentDepthManager.IsSupported)
        {
            TaskDepthStatus = "unsupported";
            if (!loggedUnsupported)
            {
                Debug.LogError("[DepthOpenXR] Environment Depth is not supported.");
                loggedUnsupported = true;
            }
            return;
        }

        if (!environmentDepthManager.enabled)
            environmentDepthManager.enabled = true;

        if (!environmentDepthManager.IsDepthAvailable)
        {
            TaskDepthStatus = "waiting_for_texture";
#if UNITY_ANDROID && !UNITY_EDITOR
            if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(OVRPermissionsRequester.ScenePermission))
                TaskDepthStatus = "scene_permission";
#endif
            if (!loggedWaiting)
            {
                Debug.LogWarning("[DepthOpenXR] Waiting for depth availability.");
                loggedWaiting = true;
            }
            return;
        }

        Texture depthTexture = FindDepthTexture(out string usedTextureName);
        if (depthTexture == null)
        {
            TaskDepthStatus = "texture_missing";
            if (!loggedNoTexture)
            {
                Debug.LogWarning(
                    "[DepthOpenXR] No global depth texture found. Tried configured/raw/preprocessed names."
                );
                loggedNoTexture = true;
            }
            return;
        }

        DispatchDepth(depthTexture, usedTextureName, CaptureMetadata(depthTexture.width, depthTexture.height), 0);
    }

    private void DispatchDepth(Texture depthTexture, string usedTextureName, MetadataSnapshot snapshot, long captureXrTimeNs)
    {
        int dstWidth = useSourceTextureResolution
            ? depthTexture.width
            : Mathf.Max(1, outputWidth);

        int dstHeight = useSourceTextureResolution
            ? depthTexture.height
            : Mathf.Max(1, outputHeight);

        EnsureBuffer(dstWidth, dstHeight);

        if (useSourceTextureResolution)
            snapshot.metadataFlags |= MetadataFlagSourceSizedOutput;

        if (!loggedReady)
        {
            Debug.LogWarning(
                $"[DepthOpenXR] Ready texture={usedTextureName}, " +
                $"type={depthTexture.GetType().Name}, " +
                $"source={depthTexture.width}x{depthTexture.height}, " +
                $"output={dstWidth}x{dstHeight}, eye={eyeIndex}, " +
                $"encoding={outputEncoding}, flags=0x{snapshot.metadataFlags:X}"
            );
            loggedReady = true;
        }

        depthToU16Shader.SetTexture(kernel, "_DepthTex", depthTexture);
        depthToU16Shader.SetBuffer(kernel, "_OutDepthU16", depthU16Buffer);

        depthToU16Shader.SetInt("_DstWidth", dstWidth);
        depthToU16Shader.SetInt("_DstHeight", dstHeight);
        depthToU16Shader.SetInt("_EyeIndex", eyeIndex);
        depthToU16Shader.SetInt("_OutputMode", (int)outputEncoding);

        depthToU16Shader.SetFloat("_MinDepthM", assumedMinDepthM);
        depthToU16Shader.SetFloat("_MaxDepthM", assumedMaxDepthM);
        depthToU16Shader.SetInt("_InputMode", depthInputMode);

        int groupsX = Mathf.CeilToInt(dstWidth / 8.0f);
        int groupsY = Mathf.CeilToInt(dstHeight / 8.0f);
        depthToU16Shader.Dispatch(kernel, groupsX, groupsY, 1);

        int capturedWidth = dstWidth;
        int capturedHeight = dstHeight;
        OutputEncoding capturedEncoding = outputEncoding;

        int generation = captureGeneration;
        int capturedEye = eyeIndex;
        readbackPending = true;
        TaskDepthStatus = "readback_pending";

        AsyncGPUReadback.Request(depthU16Buffer, request =>
        {
            readbackPending = false;
            if (!this || generation != captureGeneration) return;

            if (request.hasError)
            {
                TaskDepthStatus = "readback_error";
                Debug.LogWarning("[DepthOpenXR] Depth buffer AsyncGPUReadback failed.");
                return;
            }

            NativeArray<uint> data = request.GetData<uint>();
            int expectedCount = capturedWidth * capturedHeight;

            if (data.Length < expectedCount)
            {
                TaskDepthStatus = "readback_error";
                Debug.LogWarning(
                    $"[DepthOpenXR] Readback count too small: {data.Length}, expected {expectedCount}."
                );
                return;
            }

            byte[] bytes = new byte[expectedCount * 2];

            int nonZeroCount = 0;
            uint minCode = uint.MaxValue;
            uint maxCode = 0;

            for (int i = 0; i < expectedCount; i++)
            {
                ushort code = (ushort)Mathf.Clamp((int)data[i], 0, 65535);

                if (code > 0)
                {
                    nonZeroCount++;
                    if (code < minCode) minCode = code;
                    if (code > maxCode) maxCode = code;
                }

                bytes[i * 2 + 0] = (byte)(code & 0xFF);
                bytes[i * 2 + 1] = (byte)((code >> 8) & 0xFF);
            }

            int format = capturedEncoding == OutputEncoding.RawDepthUNorm16
                ? DepthFormatRawUNorm16LE
                : DepthFormatUInt16MillimetresLE;

            LatestFrame = new DepthFrame
            {
                captureXrTimeNs = captureXrTimeNs,
                width = capturedWidth,
                height = capturedHeight,
                sourceWidth = snapshot.sourceWidth,
                sourceHeight = snapshot.sourceHeight,

                format = format,
                depthBytes = bytes,

                eyeIndex = capturedEye,
                metadataFlags = snapshot.metadataFlags,
                fovMode = snapshot.fovMode,

                minDepth = snapshot.minDepth,
                maxDepth = snapshot.maxDepth,
                nearZ = snapshot.nearZ,
                farZ = snapshot.farZ,

                depthPosition = snapshot.position,
                depthRotation = snapshot.rotation,

                fovLeft = snapshot.fovLeft,
                fovRight = snapshot.fovRight,
                fovTop = snapshot.fovTop,
                fovDown = snapshot.fovDown,

                createTime = snapshot.createTime,
                predictedDisplayTime = snapshot.predictedDisplayTime,

                reprojectionMatrix = snapshot.reprojectionMatrix,
                zBufferParams = snapshot.zBufferParams
            };

            HasFrame = true;
            TaskDepthStatus = "qualified";
            producedFrameCount++;

            if (logEveryNFrames > 0 &&
                producedFrameCount % (ulong)logEveryNFrames == 0)
            {
                if (capturedEncoding == OutputEncoding.RawDepthUNorm16)
                {
                    Debug.LogWarning(
                        $"[DepthOpenXR] raw frame={producedFrameCount}, " +
                        $"{capturedWidth}x{capturedHeight}, eye={eyeIndex}, " +
                        $"nonzero={(float)nonZeroCount / expectedCount:0.000}, " +
                        $"code={minCode}..{maxCode}, flags=0x{snapshot.metadataFlags:X}"
                    );
                }
                else
                {
                    Debug.LogWarning(
                        $"[DepthOpenXR] metric frame={producedFrameCount}, " +
                        $"{capturedWidth}x{capturedHeight}, eye={eyeIndex}, " +
                        $"valid={(float)nonZeroCount / expectedCount:0.000}, " +
                        $"depth={minCode * 0.001f:0.000}..{maxCode * 0.001f:0.000}m, " +
                        $"flags=0x{snapshot.metadataFlags:X}"
                    );
                }
            }
        });
    }

    private Texture FindDepthTexture(out string usedName)
    {
        string[] candidates =
        {
            globalDepthTextureName,
            "_EnvironmentDepthTexture",
            "_PreprocessedEnvironmentDepthTexture"
        };

        foreach (string candidate in candidates)
        {
            if (string.IsNullOrWhiteSpace(candidate))
                continue;

            Texture texture = Shader.GetGlobalTexture(candidate);
            if (texture != null)
            {
                usedName = candidate;
                return texture;
            }
        }

        usedName = string.Empty;
        return null;
    }

    private MetadataSnapshot CaptureMetadata(int sourceWidth, int sourceHeight)
    {
        MetadataSnapshot snapshot = new MetadataSnapshot
        {
            sourceWidth = sourceWidth,
            sourceHeight = sourceHeight,
            metadataFlags = 0,
            fovMode = 0,

            minDepth = assumedMinDepthM,
            maxDepth = assumedMaxDepthM,
            nearZ = 0.1f,
            farZ = float.PositiveInfinity,

            position = Vector3.zero,
            rotation = Quaternion.identity,

            fovLeft = 0f,
            fovRight = 0f,
            fovTop = 0f,
            fovDown = 0f,

            createTime = Time.realtimeSinceStartupAsDouble,
            predictedDisplayTime = 0.0,

            reprojectionMatrix = Matrix4x4.identity,
            zBufferParams = Vector4.zero
        };

        // Public shader globals generated by EnvironmentDepthManager.
        Matrix4x4[] matrices =
            Shader.GetGlobalMatrixArray(globalReprojectionMatricesName);

        if (matrices != null &&
            eyeIndex >= 0 &&
            eyeIndex < matrices.Length &&
            IsFiniteNonZeroMatrix(matrices[eyeIndex]))
        {
            snapshot.reprojectionMatrix = matrices[eyeIndex];
            snapshot.metadataFlags |= MetadataFlagReprojectionValid;
        }

        Vector4 zParams = Shader.GetGlobalVector(globalZBufferParamsName);
        if (IsFinite(zParams) && Mathf.Abs(zParams.x) > 1e-8f)
        {
            snapshot.zBufferParams = zParams;
            snapshot.metadataFlags |= MetadataFlagZBufferValid;
        }

        if (TryReadCurrentFrameDescriptor(ref snapshot))
        {
            snapshot.metadataFlags |= MetadataFlagDescriptorValid;
        }
        else
        {
            Camera cam = viewerCamera != null ? viewerCamera : Camera.main;
            if (cam != null)
            {
                snapshot.position = cam.transform.position;
                snapshot.rotation = cam.transform.rotation;
                snapshot.nearZ = cam.nearClipPlane;
                snapshot.farZ = cam.farClipPlane;

                float halfV = cam.fieldOfView * Mathf.Deg2Rad * 0.5f;
                float halfH = Mathf.Atan(Mathf.Tan(halfV) * cam.aspect);

                snapshot.fovLeft = -halfH;
                snapshot.fovRight = halfH;
                snapshot.fovTop = halfV;
                snapshot.fovDown = -halfV;
                snapshot.fovMode = 0;
                snapshot.metadataFlags |= MetadataFlagPoseFallback;
            }
        }

        return snapshot;
    }

    private void FindDescriptorField()
    {
        if (environmentDepthManager == null)
            return;

        Type type = environmentDepthManager.GetType();
        while (type != null)
        {
            frameDescriptorsField = type.GetField(
                "frameDescriptors",
                BindingFlags.Instance |
                BindingFlags.Public |
                BindingFlags.NonPublic
            );

            if (frameDescriptorsField != null)
                return;

            type = type.BaseType;
        }
    }

    private bool TryReadCurrentFrameDescriptor(ref MetadataSnapshot snapshot)
    {
        try
        {
            if (frameDescriptorsField == null)
                FindDescriptorField();

            if (frameDescriptorsField == null)
                return false;

            object value = frameDescriptorsField.GetValue(environmentDepthManager);
            if (!(value is Array descriptors))
                return false;

            if (eyeIndex < 0 || eyeIndex >= descriptors.Length)
                return false;

            object descriptor = descriptors.GetValue(eyeIndex);
            if (descriptor == null)
                return false;

            if (TryReadBool(descriptor, "isValid", out bool isValid) && !isValid)
                return false;

            TryReadDouble(descriptor, "createTime", out snapshot.createTime);
            TryReadDouble(
                descriptor,
                "predictedDisplayTime",
                out snapshot.predictedDisplayTime
            );

            if (!TryReadVector3(descriptor, "createPoseLocation", out var position) ||
                !TryReadQuaternion(descriptor, "createPoseRotation", out var rotation))
                return false;
            snapshot.position = position;
            snapshot.rotation = rotation;

            TryReadFloat(descriptor, "nearZ", out snapshot.nearZ);
            TryReadFloat(descriptor, "farZ", out snapshot.farZ);
            TryReadFloat(descriptor, "minDepth", out snapshot.minDepth);
            TryReadFloat(descriptor, "maxDepth", out snapshot.maxDepth);

            bool gotTangentFov =
                TryReadFloatAny(
                    descriptor,
                    new[] { "fovLeftAngleTangent", "fovLeftTangent" },
                    out snapshot.fovLeft) &&
                TryReadFloatAny(
                    descriptor,
                    new[] { "fovRightAngleTangent", "fovRightTangent" },
                    out snapshot.fovRight) &&
                TryReadFloatAny(
                    descriptor,
                    new[] { "fovTopAngleTangent", "fovTopTangent" },
                    out snapshot.fovTop) &&
                TryReadFloatAny(
                    descriptor,
                    new[] { "fovDownAngleTangent", "fovDownTangent" },
                    out snapshot.fovDown);

            if (gotTangentFov)
            {
                snapshot.fovMode = 1;
            }
            else
            {
                bool gotAngleFov =
                    TryReadFloat(descriptor, "fovLeftAngle", out snapshot.fovLeft) &&
                    TryReadFloat(descriptor, "fovRightAngle", out snapshot.fovRight) &&
                    TryReadFloat(descriptor, "fovTopAngle", out snapshot.fovTop) &&
                    TryReadFloat(descriptor, "fovDownAngle", out snapshot.fovDown);

                snapshot.fovMode = gotAngleFov ? 0 : snapshot.fovMode;
            }

            return true;
        }
        catch (Exception exception)
        {
            if (!loggedDescriptorReflectionFailure)
            {
                Debug.LogWarning(
                    "[DepthOpenXR] Could not read internal frameDescriptors. " +
                    "SDK reprojection-matrix alignment remains available. " +
                    exception.Message
                );
                loggedDescriptorReflectionFailure = true;
            }
            return false;
        }
    }

    private static object GetMemberValue(object instance, string memberName)
    {
        Type type = instance.GetType();

        FieldInfo field = type.GetField(
            memberName,
            BindingFlags.Instance |
            BindingFlags.Public |
            BindingFlags.NonPublic
        );

        if (field != null)
            return field.GetValue(instance);

        PropertyInfo property = type.GetProperty(
            memberName,
            BindingFlags.Instance |
            BindingFlags.Public |
            BindingFlags.NonPublic
        );

        return property != null ? property.GetValue(instance) : null;
    }

    private static bool TryReadFloat(
        object instance,
        string memberName,
        out float value)
    {
        object raw = GetMemberValue(instance, memberName);
        if (raw == null)
        {
            value = 0f;
            return false;
        }

        try
        {
            value = Convert.ToSingle(raw);
            return IsFiniteFloat(value);
        }
        catch
        {
            value = 0f;
            return false;
        }
    }

    private static bool TryReadFloatAny(
        object instance,
        string[] names,
        out float value)
    {
        foreach (string name in names)
        {
            if (TryReadFloat(instance, name, out value))
                return true;
        }

        value = 0f;
        return false;
    }

    private static bool TryReadDouble(
        object instance,
        string memberName,
        out double value)
    {
        object raw = GetMemberValue(instance, memberName);
        if (raw == null)
        {
            value = 0.0;
            return false;
        }

        try
        {
            value = Convert.ToDouble(raw);
            return !double.IsNaN(value) && !double.IsInfinity(value);
        }
        catch
        {
            value = 0.0;
            return false;
        }
    }

    private static bool TryReadBool(
        object instance,
        string memberName,
        out bool value)
    {
        object raw = GetMemberValue(instance, memberName);
        if (raw == null)
        {
            value = false;
            return false;
        }

        try
        {
            value = Convert.ToBoolean(raw);
            return true;
        }
        catch
        {
            value = false;
            return false;
        }
    }

    private static bool TryReadVector3(
        object instance,
        string memberName,
        out Vector3 value)
    {
        object raw = GetMemberValue(instance, memberName);
        if (raw is Vector3 vector)
        {
            value = vector;
            return IsFinite(vector);
        }

        value = Vector3.zero;
        return false;
    }

    private static bool TryReadQuaternion(
        object instance,
        string memberName,
        out Quaternion value)
    {
        object raw = GetMemberValue(instance, memberName);

        if (raw is Quaternion quaternion)
        {
            value = quaternion;
            return IsFinite(quaternion);
        }

        if (raw is Vector4 vector)
        {
            value = new Quaternion(vector.x, vector.y, vector.z, vector.w);
            return IsFinite(value);
        }

        value = Quaternion.identity;
        return false;
    }

    private static bool IsFiniteFloat(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }

    private static bool IsFinite(Vector3 value)
    {
        return IsFiniteFloat(value.x) &&
               IsFiniteFloat(value.y) &&
               IsFiniteFloat(value.z);
    }

    private static bool IsFinite(Vector4 value)
    {
        return IsFiniteFloat(value.x) &&
               IsFiniteFloat(value.y) &&
               IsFiniteFloat(value.z) &&
               IsFiniteFloat(value.w);
    }

    private static bool IsFinite(Quaternion value)
    {
        return IsFiniteFloat(value.x) &&
               IsFiniteFloat(value.y) &&
               IsFiniteFloat(value.z) &&
               IsFiniteFloat(value.w);
    }

    private static bool IsFiniteNonZeroMatrix(Matrix4x4 matrix)
    {
        float magnitude = 0f;

        for (int row = 0; row < 4; row++)
        {
            for (int column = 0; column < 4; column++)
            {
                float value = matrix[row, column];
                if (!IsFiniteFloat(value))
                    return false;

                magnitude += Mathf.Abs(value);
            }
        }

        return magnitude > 1e-6f;
    }

    public bool TryGetLatestDepth(out DepthFrame frame)
    {
        frame = LatestFrame;
        return HasFrame &&
               frame != null &&
               frame.depthBytes != null &&
               frame.depthBytes.Length == frame.width * frame.height * 2;
    }
}
