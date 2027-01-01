using System;
using System.IO;
using System.Linq;
using TMPro;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Player;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;

public static class QuestPanelBuilder
{
    private const string ScenePath = "Assets/Scenes/SampleScene.unity";
    private const string Materials = "Assets/HoloSync/Materials/Panel";
    private static Color C(float r, float g, float b) => new Color(r / 255, g / 255, b / 255);

    [MenuItem("HoloSync/Refresh Quest Control Panel")]
    public static void RefreshSavedScene()
    {
        if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        Directory.CreateDirectory("Artifacts");
        string backup = "Artifacts/quest_ui_backup_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff") + ".unity";
        File.Copy(ScenePath, backup, false);
        var scene = EditorSceneManager.OpenScene(ScenePath);
        Build(UnityEngine.Object.FindFirstObjectByType<QuestSharedSpaceDemo>());
        EditorSceneManager.SaveScene(scene);
        AssetDatabase.SaveAssets();
        Debug.Log("[HoloSync] Quest control panel refreshed; previous scene: " + backup);
    }

    public static void Build(QuestSharedSpaceDemo demo)
    {
        if (demo == null || demo.rig == null || demo.rig.rightControllerAnchor == null)
            throw new InvalidOperationException("Quest HoloSync demo and right controller anchor are required");
        if (!Directory.Exists(Materials)) { Directory.CreateDirectory(Materials); AssetDatabase.Refresh(); }
        if (demo.controlPanel != null) UnityEngine.Object.DestroyImmediate(demo.controlPanel.gameObject);
        if (demo.statusText != null) UnityEngine.Object.DestroyImmediate(demo.statusText.gameObject);
        demo.statusText = null;
        var root = new GameObject("HoloSyncControlPanel").transform;
        root.SetParent(demo.rig.rightControllerAnchor, false);
        var ui = root.gameObject.AddComponent<QuestControlPanel>();
        demo.controlPanel = ui;
        Rect(root, "Panel outline", Vector3.zero, new Vector2(.806f, .606f), C(76, 119, 144));
        Rect(root, "Panel background", new Vector3(0, 0, -.002f), new Vector2(.8f, .6f), C(16, 27, 39));
        Text(root, "Title", new Vector2(-.363f, .263f), "HoloSync Quest", .42f, .028f, Color.white);
        Text(root, "Subtitle", new Vector2(.15f, .262f), "SHARED SPACE", .215f, .0125f, C(131, 202, 224));
        Rect(root, "Header divider", new Vector3(0, .224f, -.004f), new Vector2(.73f, .0015f), C(62, 92, 113));
        string[] labels = { "NETWORK", "SERVER", "SPACE", "CONTROLLER", "POSE", "OBJECTS" };
        ui.rows = new TMP_Text[labels.Length];
        for (int i = 0; i < labels.Length; i++)
        {
            float y = .187f - i * .039f;
            Text(root, labels[i] + " label", new Vector2(-.363f, y), labels[i], .154f, .0125f, C(143, 171, 191));
            ui.rows[i] = Text(root, labels[i] + " value", new Vector2(-.185f, y), "--", .548f, .018f, Color.white);
        }
        Rect(root, "Feedback background", new Vector3(0, -.078f, -.004f), new Vector2(.73f, .075f), C(27, 43, 57));
        Rect(root, "Feedback accent", new Vector3(-.364f, -.078f, -.006f), new Vector2(.003f, .075f), C(109, 210, 233));
        ui.feedbackLines = new[] {
            Text(root, "Feedback line 1", new Vector2(-.350f, -.064f), "Ready", .700f, .017f, C(219, 234, 244)),
            Text(root, "Feedback line 2", new Vector2(-.350f, -.090f), "", .700f, .017f, C(219, 234, 244)) };
        string[] titles = { "Connect", "Create cube", "Delete target" };
        string[] keys = { "RIGHT STICK", "LEFT Y", "RIGHT B" };
        ui.shortcuts = new QuestControlPanel.Shortcut[3];
        for (int i = 0; i < 3; i++)
        {
            Color face = i == 2 ? C(78, 35, 49) : C(22, 65, 94);
            Color border = i == 2 ? C(245, 145, 163) : C(106, 212, 246);
            float x = (i - 1) * .253f;
            ui.shortcuts[i] = new QuestControlPanel.Shortcut {
                outline = Rect(root, titles[i] + " border", new Vector3(x, -.180f, -.006f), new Vector2(.231f, .076f), border),
                face = Rect(root, titles[i], new Vector3(x, -.180f, -.008f), new Vector2(.225f, .070f), face),
                title = Text(root, titles[i] + " label", new Vector2(x, -.167f), titles[i], .205f, .019f, Color.white, true),
                faceColor = face, outlineColor = border };
            Text(root, keys[i], new Vector2(x, -.198f), keys[i], .205f, .011f, C(185, 214, 231), true);
        }
        Text(root, "Interaction hint", new Vector2(0, -.262f), "A show / hide   |   Aim + hold right Grip to move / rotate", .73f, .0145f, C(152, 183, 202), true);
        ui.Present("Disconnected", "pc.example.invalid:8765", "Waiting for registration", "Unity center eye / query-time pose",
            0, "none", "Press the right stick to connect. Y creates a cube.", false, false, true, true, false, false, false);
        ui.Follow(demo.rig.rightControllerAnchor, demo.rig.centerEyeAnchor, demo.statusPanelOffset, demo.statusPanelScale);
        root.gameObject.SetActive(false);
        EditorUtility.SetDirty(demo);
    }

    private static Renderer Rect(Transform root, string name, Vector3 position, Vector2 size, Color color)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Quad); go.name = name;
        go.transform.SetParent(root, false); go.transform.localPosition = position;
        go.transform.localScale = new Vector3(size.x, size.y, 1);
        UnityEngine.Object.DestroyImmediate(go.GetComponent<Collider>());
        var renderer = go.GetComponent<Renderer>(); renderer.sharedMaterial = Material(color);
        return renderer;
    }

    private static Material Material(Color color)
    {
        string path = Materials + "/" + ColorUtility.ToHtmlStringRGB(color) + ".mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (material != null) return material;
        material = new Material(Shader.Find("Universal Render Pipeline/Unlit"));
        material.SetColor("_BaseColor", color);
        AssetDatabase.CreateAsset(material, path);
        return material;
    }

    private static TMP_Text Text(Transform root, string name, Vector2 position, string value,
        float width, float height, Color color, bool centered = false)
    {
        var go = new GameObject(name, typeof(RectTransform)); go.transform.SetParent(root, false);
        var text = go.AddComponent<TextMeshPro>(); text.font = TMP_Settings.defaultFontAsset;
        text.fontSize = 3; text.enableAutoSizing = false; text.richText = false;
        text.textWrappingMode = TextWrappingModes.NoWrap; text.overflowMode = TextOverflowModes.Overflow;
        text.maxVisibleLines = 1; text.raycastTarget = false; text.color = color;
        text.rectTransform.pivot = centered ? new Vector2(.5f, .5f) : new Vector2(0, .5f);
        // Measure without clipping first; a small initial rectangle can ellipsize even the calibration glyphs.
        text.rectTransform.sizeDelta = new Vector2(10, 10);
        text.alignment = centered ? TextAlignmentOptions.Center : TextAlignmentOptions.MidlineLeft;
        text.text = "Ag"; text.ForceMeshUpdate(true, true);
        if (text.textBounds.size.y <= 0) throw new Exception("Font has no visible calibration glyphs: " + name);
        text.fontSize *= height / text.textBounds.size.y;
        text.rectTransform.sizeDelta = new Vector2(width, height * 1.8f);
        text.rectTransform.anchoredPosition3D = new Vector3(position.x, position.y, -.014f);
        text.overflowMode = TextOverflowModes.Ellipsis;
        text.text = value; text.ForceMeshUpdate(true, true);
        return text;
    }

    [MenuItem("HoloSync/Render Quest Control Panel Preview")]
    public static void RenderPreview()
    {
        RefreshSavedScene();
        var demo = UnityEngine.Object.FindFirstObjectByType<QuestSharedSpaceDemo>();
        if (demo.controlPanel == null) throw new Exception("Control panel migration did not complete");
        string[] args = Environment.GetCommandLineArgs(); int index = Array.IndexOf(args, "-holosyncPreviewPath");
        string output = index >= 0 && index + 1 < args.Length ? args[index + 1] : "Artifacts/QuestUI";
        Directory.CreateDirectory(output);
        var scene = EditorSceneManager.NewPreviewScene();
        try
        {
            var clone = UnityEngine.Object.Instantiate(demo.controlPanel.gameObject);
            SceneManager.MoveGameObjectToScene(clone, scene);
            clone.SetActive(true); clone.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity); clone.transform.localScale = Vector3.one;
            var ui = clone.GetComponent<QuestControlPanel>();
            var cameraObject = new GameObject("Quest panel preview camera"); SceneManager.MoveGameObjectToScene(cameraObject, scene);
            var camera = cameraObject.AddComponent<Camera>(); camera.scene = scene;
            camera.orthographic = true; camera.orthographicSize = .335f; camera.aspect = 4f / 3;
            camera.clearFlags = CameraClearFlags.SolidColor; camera.backgroundColor = C(8, 14, 22);
            camera.transform.position = new Vector3(0, 0, -1); camera.nearClipPlane = .1f; camera.farClipPlane = 3;
            camera.allowHDR = false; camera.GetUniversalAdditionalCameraData().renderPostProcessing = false;
            ui.Present("Disconnected", "pc.example.invalid:8765", "Waiting for registration", "Unity center eye / query-time pose",
                0, "none", "Press the right stick to connect. Y creates a cube.", false, false, true, true, false, false, false);
            Capture(camera, ui, Path.Combine(output, "quest-panel-disconnected.png"));
            ui.Present("Connected", "pc.example.invalid:8765", "Calibration loaded / verify physical alignment", "Unity center eye / query-time pose",
                3, "cube targeted", "Hold the right Grip and move / rotate the controller.", true, true, true, true, false, true, false);
            Capture(camera, ui, Path.Combine(output, "quest-panel-connected.png"));
            ui.Flash(1);
            Capture(camera, ui, Path.Combine(output, "quest-panel-key-feedback.png"), () => ui.Present("Connected", "pc.example.invalid:8765",
                "Calibration loaded / verify physical alignment", "Unity center eye / query-time pose", 4, "none", "Created 15 cm cube",
                true, true, true, true, false, false, false));
            string longValue = new string('W', 200) + "\nLong error details";
            ui.gameObject.SetActive(false); ui.gameObject.SetActive(true);
            ui.Present(longValue, longValue, longValue, longValue, 123456, longValue, longValue, false, false, false, false, false, false, false);
            Capture(camera, ui, Path.Combine(output, "quest-panel-long-message.png"));
            var anchor = new GameObject("Simulated right controller").transform;
            SceneManager.MoveGameObjectToScene(anchor.gameObject, scene);
            anchor.SetPositionAndRotation(new Vector3(.3f, -.2f, .6f), Quaternion.Euler(10, 30, 20));
            ui.Follow(anchor, camera.transform, demo.statusPanelOffset, demo.statusPanelScale);
            if (Vector3.Distance(ui.transform.position, anchor.TransformPoint(demo.statusPanelOffset)) > .00001f ||
                Vector3.Dot(ui.transform.forward, (ui.transform.position - camera.transform.position).normalized) < .999f)
                throw new Exception("Right controller following or readable-facing rotation failed");
            ui.gameObject.SetActive(false);
            if (ui.GetComponentsInChildren<Renderer>(true).Any(renderer => renderer.enabled && renderer.gameObject.activeInHierarchy))
                throw new Exception("Hidden panel is still rendered");
            string scripts = Path.Combine(output, "android_scripts"); Directory.CreateDirectory(scripts);
            var compiled = PlayerBuildInterface.CompilePlayerScripts(new ScriptCompilationSettings {
                target = BuildTarget.Android, group = BuildTargetGroup.Android, options = ScriptCompilationOptions.None }, scripts);
            if (compiled.assemblies == null || compiled.assemblies.Count == 0 || !File.Exists(Path.Combine(scripts, "Assembly-CSharp.dll")))
                throw new Exception("Android Player script compilation did not produce Assembly-CSharp.dll");
            File.WriteAllText(Path.Combine(output, "validation.txt"), "PASS: Unity Editor and Android Player scripts compiled (" + compiled.assemblies.Count +
                " assemblies); bounded single-line values and two-line feedback; no panel colliders; right-controller follow and facing direction; visibility; four rendered preview states. Example data only; hardware not verified; APK not rebuilt.\n");
        }
        finally { EditorSceneManager.ClosePreviewScene(scene); }
        Debug.Log("[HoloSync] Quest panel previews and checks: " + output);
    }

    private static void Capture(Camera camera, QuestControlPanel ui, string path, Action before = null)
    {
        before?.Invoke();
        foreach (var text in ui.GetComponentsInChildren<TMP_Text>()) text.ForceMeshUpdate(true, true);
        var target = new RenderTexture(1600, 1200, 24, RenderTextureFormat.ARGB32);
        target.Create();
        try
        {
            RenderPipeline.SubmitRenderRequest(camera, new UniversalRenderPipeline.SingleCameraRequest { destination = target });
            RenderTexture.active = target;
            var image = new Texture2D(target.width, target.height, TextureFormat.RGB24, false);
            image.ReadPixels(new UnityEngine.Rect(0, 0, target.width, target.height), 0, 0); image.Apply();
            File.WriteAllBytes(path, image.EncodeToPNG()); UnityEngine.Object.DestroyImmediate(image);
            Validate(ui);
        }
        finally { RenderTexture.active = null; UnityEngine.Object.DestroyImmediate(target); }
    }

    private static void Validate(QuestControlPanel ui)
    {
        if (ui.GetComponentsInChildren<Collider>(true).Length != 0) throw new Exception("Shortcut panel must not block object rays");
        foreach (var text in ui.GetComponentsInChildren<TMP_Text>())
        {
            Bounds bounds = text.textBounds;
            if (!string.IsNullOrWhiteSpace(text.text) && bounds.size.y <= 0)
                throw new Exception("Text is not visible: " + text.gameObject.name);
            if (bounds.size.x > text.rectTransform.rect.width + .002f || bounds.size.y > text.rectTransform.rect.height + .002f)
                throw new Exception("Text overflow: " + text.gameObject.name + " bounds=" + bounds.size + " rect=" + text.rectTransform.rect.size);
        }
        foreach (var row in ui.rows)
            if (row.textWrappingMode != TextWrappingModes.NoWrap || row.text.Contains("\n")) throw new Exception("Status row wrapping enabled");
        var hint = ui.transform.Find("Interaction hint").GetComponent<TMP_Text>();
        if (Mathf.Abs(hint.rectTransform.anchoredPosition.y + .262f) > .0001f)
            throw new Exception("Footer moved into the status area");
        for (int i = 0; i < ui.rows.Length; i++)
            if (Mathf.Abs(ui.rows[i].rectTransform.anchoredPosition.y - (.187f - i * .039f)) > .0001f)
                throw new Exception("Status row position changed: " + i);
        foreach (var line in ui.feedbackLines)
            if (line.textWrappingMode != TextWrappingModes.NoWrap || line.rectTransform.anchoredPosition.y < -.100f)
                throw new Exception("Feedback moved into the shortcut area");
    }
}

// Source-only updates must not silently ship the old, overlapping HUD.
public sealed class QuestPanelBuildValidation : IProcessSceneWithReport
{
    public int callbackOrder => 0;
    public void OnProcessScene(Scene scene, BuildReport report)
    {
        if (report == null) return;
        foreach (var demo in scene.GetRootGameObjects().SelectMany(root => root.GetComponentsInChildren<QuestSharedSpaceDemo>(true)))
            if (demo.controlPanel == null) throw new BuildFailedException("Refresh the Quest control panel using HoloSync > Refresh Quest Control Panel before building.");
    }
}
