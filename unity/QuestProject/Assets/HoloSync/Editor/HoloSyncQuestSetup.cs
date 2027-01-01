using HoloSync;
using TMPro;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class HoloSyncQuestSetup
{
    [MenuItem("HoloSync/Install Quest Demo In Current Scene")]
    public static void Install()
    {
        if (EditorApplication.isPlaying) throw new System.InvalidOperationException("Stop Play mode before installing");
        if (GameObject.Find("HoloSync") != null) { Debug.Log("[HoloSync] Already installed"); return; }
        var rig = Object.FindFirstObjectByType<OVRCameraRig>();
        if (rig == null) throw new System.InvalidOperationException("OVRCameraRig is required");
        if (!rig.centerEyeAnchor || !rig.rightControllerAnchor || !rig.leftControllerAnchor)
            throw new System.InvalidOperationException("Use an OVRCameraRig with center eye and both controller anchors.");
        if (!TMP_Settings.defaultFontAsset)
            throw new System.InvalidOperationException("Import TMP Essential Resources before installing the panel.");
        if (!Shader.Find("Universal Render Pipeline/Unlit"))
            throw new System.InvalidOperationException("Install and configure the Universal Render Pipeline first.");
        var root = new GameObject("HoloSync");
        Undo.RegisterCreatedObjectUndo(root, "Install HoloSync");
        var client = root.AddComponent<SharedSceneClient>();
        var registration = root.AddComponent<MockRegistrationProvider>();
        var shared = new GameObject("SharedSpaceRoot");
        shared.transform.SetParent(root.transform, false);
        var mapping = shared.AddComponent<SharedSpaceRoot>();
        var serialized = new SerializedObject(mapping);
        serialized.FindProperty("registrationProvider").objectReferenceValue = registration;
        serialized.ApplyModifiedPropertiesWithoutUndo();
        var view = root.AddComponent<SharedSceneView>();
        view.client = client; view.sharedRoot = shared.transform;
        view.cubePrefab = MakePrefab(PrimitiveType.Cube, "SharedCube");
        view.spherePrefab = MakePrefab(PrimitiveType.Sphere, "SharedSphere");
        var demo = root.AddComponent<QuestSharedSpaceDemo>();
        demo.client = client; demo.sceneView = view; demo.rig = rig;
        var ray = new GameObject("CollaborationPointer");
        ray.transform.SetParent(root.transform, false);
        demo.pointer = ray.AddComponent<LineRenderer>();
        demo.pointer.sharedMaterial = MakeMaterial("Ray", Color.cyan);
        demo.pointer.positionCount = 2; demo.pointer.startWidth = .002f; demo.pointer.endWidth = .002f;
        demo.pointer.useWorldSpace = true; demo.pointer.enabled = false;
        QuestPanelBuilder.Build(demo);
        EditorSceneManager.MarkSceneDirty(root.scene);
        Selection.activeGameObject = root;
        Debug.Log("[HoloSync] Installed independent Quest collaboration demo");
    }

    private static Material MakeMaterial(string name, Color color)
    {
        const string folder = "Assets/HoloSync/Materials";
        if (!AssetDatabase.IsValidFolder(folder)) AssetDatabase.CreateFolder("Assets/HoloSync", "Materials");
        string path = folder + "/" + name + ".mat";
        var existing = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (existing) return existing;
        var shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (!shader) throw new System.InvalidOperationException("Install and configure URP before creating the demo.");
        var material = new Material(shader);
        material.SetColor("_BaseColor", color);
        AssetDatabase.CreateAsset(material, path);
        return material;
    }

    [MenuItem("HoloSync/Install Optional Quest RGB-D")]
    public static void InstallCamera()
    {
        if (EditorApplication.isPlaying) throw new System.InvalidOperationException("Stop Play mode before installing.");
        var demo = Object.FindFirstObjectByType<QuestSharedSpaceDemo>();
        if (!demo || !demo.rig || !demo.rig.centerEyeAnchor)
            throw new System.InvalidOperationException("Install the Quest demo with an OVRCameraRig first.");
        var viewer = demo.rig.centerEyeAnchor.GetComponent<Camera>();
        var shader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/DepthToU16_SdkAlignmentSafe.compute");
        if (!viewer || !shader) throw new System.InvalidOperationException("Check the center eye camera and depth compute shader.");
        if (Object.FindFirstObjectByType<QuestCameraBinaryTcpStreamer>(FindObjectsInactive.Include) ||
            Object.FindFirstObjectByType<Meta.XR.PassthroughCameraAccess>(FindObjectsInactive.Include) ||
            Object.FindFirstObjectByType<Meta.XR.EnvironmentDepth.EnvironmentDepthManager>(FindObjectsInactive.Include))
            throw new System.InvalidOperationException("A sensor rig already exists. Check the existing references instead of adding duplicate providers.");

        var root = new GameObject("HoloSync RGB-D");
        Undo.RegisterCreatedObjectUndo(root, "Install HoloSync RGB-D");
        root.transform.SetParent(demo.transform, false);
        var camera = root.AddComponent<Meta.XR.PassthroughCameraAccess>();
        camera.enabled = false; // The sender selects a supported native mode before enabling it.
        var settings = new SerializedObject(camera);
        settings.FindProperty("CameraPosition").intValue = 0;
        settings.ApplyModifiedPropertiesWithoutUndo();
        var manager = root.AddComponent<Meta.XR.EnvironmentDepth.EnvironmentDepthManager>();
        var managerSettings = new SerializedObject(manager);
        managerSettings.FindProperty("_occlusionShadersMode").intValue =
            (int)Meta.XR.EnvironmentDepth.OcclusionShadersMode.HardOcclusion;
        managerSettings.FindProperty("_removeHands").boolValue = false;
        managerSettings.ApplyModifiedPropertiesWithoutUndo();
        var depth = root.AddComponent<QuestDepthMapProviderOpenXR>();
        var depthSettings = new SerializedObject(depth);
        depthSettings.FindProperty("environmentDepthManager").objectReferenceValue = manager;
        depthSettings.FindProperty("viewerCamera").objectReferenceValue = viewer;
        depthSettings.FindProperty("depthToU16Shader").objectReferenceValue = shader;
        depthSettings.FindProperty("eyeIndex").intValue = 0;
        depthSettings.ApplyModifiedPropertiesWithoutUndo();
        var stream = root.AddComponent<QuestCameraBinaryTcpStreamer>();
        var streamSettings = new SerializedObject(stream);
        streamSettings.FindProperty("cameraAccess").objectReferenceValue = camera;
        streamSettings.FindProperty("depthMapProvider").objectReferenceValue = depth;
        streamSettings.ApplyModifiedPropertiesWithoutUndo();
        EditorSceneManager.MarkSceneDirty(root.scene);
        Selection.activeGameObject = root;
    }


    private static GameObject MakePrefab(PrimitiveType type, string name)
    {
        const string folder = "Assets/HoloSync/Prefabs";
        if (!AssetDatabase.IsValidFolder(folder)) AssetDatabase.CreateFolder("Assets/HoloSync", "Prefabs");
        string path = folder + "/" + name + ".prefab";
        var existing = AssetDatabase.LoadAssetAtPath<GameObject>(path);
        if (existing != null) return existing;
        var temporary = GameObject.CreatePrimitive(type);
        temporary.name = name;
        temporary.GetComponent<Renderer>().sharedMaterial = MakeMaterial("SharedObject", Color.red);
        var prefab = PrefabUtility.SaveAsPrefabAsset(temporary, path);
        Object.DestroyImmediate(temporary);
        return prefab;
    }
}
