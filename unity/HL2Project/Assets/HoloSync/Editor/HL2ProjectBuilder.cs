using System;
using System.IO;
using System.Linq;
using HoloSync;
using HoloSync.HL2;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEditor.XR.OpenXR.Features;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.XR;
using UnityEngine.Rendering;
using UnityEngine.XR.Management;
using UnityEngine.XR.OpenXR;

public static class HL2ProjectBuilder
{
    private const string ScenePath = "Assets/Scenes/HoloSyncHL2.unity";
    [MenuItem("HoloSync/HL2/Configure Project")]
    public static void Configure()
    {
        PlayerSettings.companyName = "HoloSync";
        PlayerSettings.productName = "HoloSyncHL2";
        PlayerSettings.SetApplicationIdentifier(BuildTargetGroup.WSA, "HoloSync.HL2");
        PlayerSettings.SetScriptingBackend(BuildTargetGroup.WSA, ScriptingImplementation.IL2CPP);
        PlayerSettings.SetApiCompatibilityLevel(BuildTargetGroup.WSA, ApiCompatibilityLevel.NET_Unity_4_8);
        PlayerSettings.colorSpace = ColorSpace.Linear;
        PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.WSAPlayer, false);
        PlayerSettings.SetGraphicsAPIs(BuildTarget.WSAPlayer, new[] { GraphicsDeviceType.Direct3D11 });
        PlayerSettings.WSA.packageName = "HoloSyncHL2";
        PlayerSettings.WSA.applicationDescription = "HoloSync HL2 collaboration with optional sensor streaming";
        foreach (var capability in new[] { PlayerSettings.WSACapability.InternetClient, PlayerSettings.WSACapability.InternetClientServer,
            PlayerSettings.WSACapability.PrivateNetworkClientServer, PlayerSettings.WSACapability.SpatialPerception,
#if HOLOSYNC_HL2SS
            PlayerSettings.WSACapability.WebCam, PlayerSettings.WSACapability.Microphone, PlayerSettings.WSACapability.GazeInput,
#endif
        })
            PlayerSettings.WSA.SetCapability(capability, true);
        EditorUserBuildSettings.wsaArchitecture = "ARM64";
        PlayerSettings.WSA.SetTargetDeviceFamily(PlayerSettings.WSATargetFamily.Holographic, true);
        PlayerSettings.WSA.transparentSwapchain = true;
        EditorUserBuildSettings.wsaUWPBuildType = WSAUWPBuildType.D3D;
        EditorUserBuildSettings.wsaUWPSDK = "10.0.22621.0";
        var player = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/ProjectSettings.asset")[0]);
        player.FindProperty("activeInputHandler").intValue = 1;
        player.ApplyModifiedPropertiesWithoutUndo();
        ConfigureXR();
        if (!File.Exists(ScenePath)) CreateScene();
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindObjectOfType<HL2CollaborationDemo>();
        if (demo.controlPanel == null || demo.controlPanel.buttons == null ||
            !Array.Exists(demo.controlPanel.buttons, button => button != null && button.action == "task")) HL2PanelBuilder.Build(demo);
        var registration = demo.GetComponent<FileRegistrationProvider>();
        if (registration == null) registration = demo.gameObject.AddComponent<FileRegistrationProvider>();
        demo.registration = registration;
        var mapping = new SerializedObject(demo.view.sharedRoot.GetComponent<SharedSpaceRoot>());
        mapping.FindProperty("registrationProvider").objectReferenceValue = registration;
        mapping.ApplyModifiedPropertiesWithoutUndo();
        EditorSceneManager.SaveScene(scene);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        AssetDatabase.SaveAssets();
        Directory.CreateDirectory("Artifacts");
        File.WriteAllText("Artifacts/configuration.txt", "Unity " + Application.unityVersion + "\nUWP ARM64 IL2CPP\n" +
            string.Join("\n", OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.WSA).GetFeatures<UnityEngine.XR.OpenXR.Features.OpenXRFeature>()
                .Where(f => f.enabled).Select(f => f.GetType().FullName)));
        Debug.Log("[HoloSync] HL2 project configured");
    }

    private static void ConfigureXR()
    {
        Directory.CreateDirectory("Assets/XR");
        AssetDatabase.Refresh();
        if (!EditorBuildSettings.TryGetConfigObject(XRGeneralSettings.k_SettingsKey, out XRGeneralSettingsPerBuildTarget settings))
        {
            settings = ScriptableObject.CreateInstance<XRGeneralSettingsPerBuildTarget>();
            AssetDatabase.CreateAsset(settings, "Assets/XR/XRGeneralSettingsPerBuildTarget.asset");
            EditorBuildSettings.AddConfigObject(XRGeneralSettings.k_SettingsKey, settings, true);
        }
        if (!settings.HasManagerSettingsForBuildTarget(BuildTargetGroup.WSA)) settings.CreateDefaultManagerSettingsForBuildTarget(BuildTargetGroup.WSA);
        var general = settings.SettingsForBuildTarget(BuildTargetGroup.WSA);
        general.InitManagerOnStart = true;
        if (!XRPackageMetadataStore.AssignLoader(general.Manager, "UnityEngine.XR.OpenXR.OpenXRLoader", BuildTargetGroup.WSA))
            throw new Exception("Could not assign OpenXR loader");
        OpenXRFeatureSetManager.InitializeFeatureSets();
        var features = OpenXRFeatureSetManager.GetFeatureSetWithId(BuildTargetGroup.WSA, "com.microsoft.openxr.featureset.hololens");
        if (features == null) throw new Exception("Microsoft HoloLens feature group is missing");
        features.isEnabled = true;
        OpenXRFeatureSetManager.SetFeaturesFromEnabledFeatureSets(BuildTargetGroup.WSA);
        var xr = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.WSA);
        var handProfile = xr.GetFeature<UnityEngine.XR.OpenXR.Features.Interactions.MicrosoftHandInteraction>();
        if (handProfile == null) throw new Exception("Microsoft hand interaction profile missing");
        handProfile.enabled = true;
        EditorUtility.SetDirty(handProfile);
        xr.renderMode = OpenXRSettings.RenderMode.SinglePassInstanced;
        xr.depthSubmissionMode = OpenXRSettings.DepthSubmissionMode.Depth16Bit;
        EditorUtility.SetDirty(xr); EditorUtility.SetDirty(settings); EditorUtility.SetDirty(general); EditorUtility.SetDirty(general.Manager);
    }

    private static void CreateScene()
    {
        Directory.CreateDirectory("Assets/Scenes"); Directory.CreateDirectory("Assets/HoloSync/Prefabs"); Directory.CreateDirectory("Assets/HoloSync/Materials");
        AssetDatabase.Refresh();
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var head = new GameObject("Main Camera"); head.tag = "MainCamera";
        var camera = head.AddComponent<Camera>(); camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = Color.clear; camera.nearClipPlane = .1f; camera.farClipPlane = 20;
        head.AddComponent<AudioListener>(); head.AddComponent<EditorFlyCamera>();
        var driver = head.AddComponent<TrackedPoseDriver>();
        driver.positionInput = new InputActionProperty(new InputAction("Head position", InputActionType.Value, "<XRHMD>/centerEyePosition"));
        driver.rotationInput = new InputActionProperty(new InputAction("Head rotation", InputActionType.Value, "<XRHMD>/centerEyeRotation"));
        driver.trackingStateInput = new InputActionProperty(new InputAction("Head tracking", InputActionType.Value, "<XRHMD>/trackingState"));
        var app = new GameObject("HoloSync HL2");
        var client = app.AddComponent<SharedSceneClient>();
        var registration = app.AddComponent<MockRegistrationProvider>();
        var shared = new GameObject("SharedSpaceRoot"); shared.transform.SetParent(app.transform, false);
        var mapping = shared.AddComponent<SharedSpaceRoot>();
        var serialized = new SerializedObject(mapping); serialized.FindProperty("registrationProvider").objectReferenceValue = registration; serialized.ApplyModifiedPropertiesWithoutUndo();
        var view = app.AddComponent<SharedSceneView>(); view.client = client; view.sharedRoot = shared.transform;
        Material objectMaterial = Material("Shared cyan", new Color(.05f, .8f, 1));
        view.cubePrefab = Prefab(PrimitiveType.Cube, "SharedCube", objectMaterial);
        view.spherePrefab = Prefab(PrimitiveType.Sphere, "SharedSphere", objectMaterial);
        var sensors = app.AddComponent<HL2SensorService>();
        var tracking = app.AddComponent<HL2TrackingProvider>(); tracking.head = head.transform;
        var hands = app.AddComponent<HL2HandInput>(); hands.head = head.transform;
        var demo = app.AddComponent<HL2CollaborationDemo>(); demo.client = client; demo.view = view;
        demo.sensors = sensors; demo.hands = hands; demo.head = head.transform;
        var panel = new GameObject("World anchored control panel"); panel.transform.position = new Vector3(0, HL2ControlPanel.VerticalOffset, HL2ControlPanel.ViewDistance); demo.panel = panel.transform;
        HL2PanelBuilder.Build(demo);
        var line = new GameObject("Gaze pointer"); line.transform.SetParent(app.transform, false);
        demo.pointer = line.AddComponent<LineRenderer>(); demo.pointer.sharedMaterial = objectMaterial;
        demo.pointer.positionCount = 2; demo.pointer.startWidth = .001f; demo.pointer.endWidth = .001f;
        demo.pointer.useWorldSpace = true;
        EditorSceneManager.SaveScene(scene, ScenePath);
    }
    private static TextMesh Text(Transform parent, string name, Vector3 position, string value, float size)
    {
        var go = new GameObject(name); go.transform.SetParent(parent, false); go.transform.localPosition = position;
        var text = go.AddComponent<TextMesh>(); text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        text.GetComponent<Renderer>().sharedMaterial = text.font.material;
        text.fontSize = 48; text.characterSize = size; text.anchor = TextAnchor.UpperLeft; text.text = value; text.color = Color.white;
        return text;
    }
    private static Material Material(string name, Color color)
    {
        var result = new Material(Shader.Find("Unlit/Color")); result.color = color;
        AssetDatabase.CreateAsset(result, "Assets/HoloSync/Materials/" + name + ".mat"); return result;
    }
    private static GameObject Prefab(PrimitiveType type, string name, Material material)
    {
        var temp = GameObject.CreatePrimitive(type); temp.name = name; temp.GetComponent<Renderer>().sharedMaterial = material;
        var result = PrefabUtility.SaveAsPrefabAsset(temp, "Assets/HoloSync/Prefabs/" + name + ".prefab");
        UnityEngine.Object.DestroyImmediate(temp); return result;
    }

    [MenuItem("HoloSync/HL2/Export UWP ARM64")]
    public static void Export()
    {
        EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindObjectOfType<HL2CollaborationDemo>();
        if (demo != null && (demo.controlPanel == null || demo.controlPanel.buttons == null ||
            !Array.Exists(demo.controlPanel.buttons, button => button != null && button.action == "task")))
        {
            HL2PanelBuilder.RefreshSavedScene();
        }
        Directory.CreateDirectory("Artifacts");
        string[] arguments = Environment.GetCommandLineArgs();
        if (Array.IndexOf(arguments, "-holosyncTaskPreview") >= 0)
            HoloSync.Editor.ColorSortHardwareCheck.RenderPreviewOnly();
        int pathIndex = Array.IndexOf(arguments, "-holosyncExportPath");
        string exportPath = pathIndex >= 0 && pathIndex+1 < arguments.Length ? arguments[pathIndex+1] : "Builds/UWP";
        int versionIndex = Array.IndexOf(arguments, "-holosyncPackageVersion");
        if (versionIndex >= 0)
        {
            if (versionIndex + 1 >= arguments.Length || !Version.TryParse(arguments[versionIndex + 1], out var version) ||
                version.Build < 0 || version.Revision < 0)
                throw new ArgumentException("Specify a four-part UWP package version");
            PlayerSettings.WSA.packageVersion = version;
        }
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions { scenes = new[] { ScenePath },
            target = BuildTarget.WSAPlayer, locationPathName = exportPath, options = BuildOptions.None });
        File.WriteAllText("Artifacts/build-summary.txt", report.summary.result + "\nErrors: " + report.summary.totalErrors + "\n" + report.summary.totalTime);
        if (report.summary.result != BuildResult.Succeeded) throw new Exception("UWP export failed: " + report.summary.result);
    }
}
