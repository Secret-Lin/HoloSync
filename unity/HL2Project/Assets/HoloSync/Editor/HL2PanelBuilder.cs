using System;
using System.IO;
using HoloSync.HL2;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>Builds the same bounded panel for the saved scene and preview renders.</summary>
public static class HL2PanelBuilder
{
    private const string ScenePath = "Assets/Scenes/HoloSyncHL2.unity";
    private const string MaterialPath = "Assets/HoloSync/Materials/Panel/";
    private static Color C(float r, float g, float b) => new Color(r / 255, g / 255, b / 255);

    [MenuItem("HoloSync/HL2/Refresh Control Panel")]
    public static void RefreshSavedScene()
    {
        string backup = "Artifacts/ui_backup_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff") + ".unity";
        Directory.CreateDirectory("Artifacts");
        File.Copy(ScenePath, backup, false);
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindObjectOfType<HL2CollaborationDemo>();
        Build(demo);
        demo.PlacePanel();
        EditorSceneManager.SaveScene(scene);
        AssetDatabase.SaveAssets();
        Debug.Log("[HoloSync] Refreshed control panel; previous scene: " + backup);
    }

    public static void Build(HL2CollaborationDemo demo)
    {
        if (demo == null || demo.panel == null) throw new InvalidOperationException("HL2 panel is missing");
        // Only replace the known generated UI, preserving other scene objects and panel placement.
        string[] legacy = { "Status", "Connect", "Create cube", "Delete selected", "Connect label", "Create cube label", "Delete selected label", "Interface" };
        foreach (string name in legacy)
        {
            Transform old = demo.panel.Find(name);
            if (old != null) UnityEngine.Object.DestroyImmediate(old.gameObject);
        }
        var ui = demo.panel.GetComponent<HL2ControlPanel>();
        if (ui == null) ui = demo.panel.gameObject.AddComponent<HL2ControlPanel>();
        demo.controlPanel = ui; demo.status = null;
        var root = new GameObject("Interface").transform; root.SetParent(demo.panel, false);
        Rect(root, "Panel outline", Vector3.zero, new Vector2(.806f, .606f), C(76, 119, 144));
        Rect(root, "Panel background", new Vector3(0, 0, -.002f), new Vector2(.8f, .6f), C(16, 27, 39));
        Text(root, "Title", new Vector2(-.363f, .263f), "HoloSync HL2", .40f, .028f, Color.white);
        Text(root, "Subtitle", new Vector2(.15f, .262f), "SHARED SPACE", .215f, .0125f, C(131, 202, 224));
        Rect(root, "Header divider", new Vector3(0, .224f, -.004f), new Vector2(.73f, .0015f), C(62, 92, 113));
        string[] names = { "NETWORK", "SERVER", "SPACE", "SENSORS", "POSE", "OBJECTS" };
        ui.rows = new TextMesh[names.Length];
        for (int i = 0; i < names.Length; i++)
        {
            float y = .187f - i * .039f;
            Text(root, names[i] + " label", new Vector2(-.363f, y), names[i], .135f, .0125f, C(143, 171, 191));
            ui.rows[i] = Text(root, names[i] + " value", new Vector2(-.185f, y), "--", .548f, .018f, Color.white);
        }
        Rect(root, "Feedback background", new Vector3(0, -.078f, -.004f), new Vector2(.73f, .075f), C(27, 43, 57));
        Rect(root, "Feedback accent", new Vector3(-.364f, -.078f, -.006f), new Vector2(.003f, .075f), C(109, 210, 233));
        ui.feedbackLines = new[] {
            Text(root, "Feedback line 1", new Vector2(-.350f, -.064f), "Ready", .700f, .017f, C(219, 234, 244)),
            Text(root, "Feedback line 2", new Vector2(-.350f, -.090f), "", .700f, .017f, C(219, 234, 244)) };
        string[] titles = { "Connect", "Create cube", "Delete selected" };
        string[] actions = { "connect", "create", "delete" };
        ui.buttons = new HL2ActionButton[3];
        for (int i = 0; i < 3; i++)
        {
            Color face = i == 2 ? C(78, 35, 49) : C(22, 65, 94);
            Color border = i == 2 ? C(245, 145, 163) : C(106, 212, 246);
            float x = (i - 1) * .253f;
            var outline = Rect(root, titles[i] + " border", new Vector3(x, -.180f, -.006f), new Vector2(.231f, .076f), border);
            var fill = Rect(root, titles[i], new Vector3(x, -.180f, -.008f), new Vector2(.225f, .070f), face);
            // Decorative meshes never block either hand's ray. Only action faces have colliders.
            var hit = fill.gameObject.AddComponent<BoxCollider>(); hit.size = new Vector3(1, 1, .01f);
            var button = fill.gameObject.AddComponent<HL2ActionButton>();
            button.action = actions[i]; button.face = fill; button.outline = outline;
            button.faceColor = face; button.outlineColor = border;
            button.label = Text(root, titles[i] + " text", new Vector2(x, -.180f), titles[i], .205f, .020f, Color.white, TextAnchor.MiddleCenter);
            ui.buttons[i] = button;
        }
        // A compact fourth navigation control returns to the physical task UI.
        var taskFill = Rect(root, "Task mode", new Vector3(0, -.262f, -.008f), new Vector2(.225f, .041f), C(22, 65, 94));
        var taskHit = taskFill.gameObject.AddComponent<BoxCollider>(); taskHit.size = new Vector3(1, 1, .01f);
        var taskButton = taskFill.gameObject.AddComponent<HL2ActionButton>(); taskButton.action = "task";
        taskButton.face = taskFill; taskButton.faceColor = C(22, 65, 94);
        taskButton.label = Text(root, "Task mode label", new Vector2(0, -.262f), "Color task", .205f, .016f, Color.white, TextAnchor.MiddleCenter);
        Array.Resize(ref ui.buttons, 4); ui.buttons[3] = taskButton;
        ui.Present("Disconnected", "ws://pc.example.invalid:8765", "Waiting for registration", "Waiting for hl2ss",
            "Waiting for native pose", 0, "AIM AT AN OBJECT", "Point at Connect and pinch with the same hand.", false, false, false, false, null);
        EditorUtility.SetDirty(demo); EditorUtility.SetDirty(ui);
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
        if (!Directory.Exists(MaterialPath)) { Directory.CreateDirectory(MaterialPath); AssetDatabase.Refresh(); }
        string path = MaterialPath + ColorUtility.ToHtmlStringRGB(color) + ".mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (material != null) return material;
        material = new Material(Shader.Find("Unlit/Color")) { color = color };
        AssetDatabase.CreateAsset(material, path);
        return material;
    }

    private static TextMesh Text(Transform root, string name, Vector2 position, string value,
        float width, float height, Color color, TextAnchor anchor = TextAnchor.MiddleLeft)
    {
        var go = new GameObject(name); go.transform.SetParent(root, false);
        go.transform.localPosition = new Vector3(position.x, position.y, -.014f);
        var text = go.AddComponent<TextMesh>(); text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        text.GetComponent<Renderer>().sharedMaterial = text.font.material;
        text.fontSize = 96; text.anchor = anchor; text.richText = false; text.color = color;
        HL2ControlPanel.Fit(text, value, width, height);
        return text;
    }

    [MenuItem("HoloSync/HL2/Render Control Panel Preview")]
    public static void RenderPreview()
    {
        RefreshSavedScene();
        var demo = UnityEngine.Object.FindObjectOfType<HL2CollaborationDemo>();
        var ui = demo.controlPanel;
        string[] args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, "-holosyncPreviewPath");
        string output = index >= 0 && index + 1 < args.Length ? args[index + 1] : "Artifacts/UI";
        Directory.CreateDirectory(output);
        var cameraObject = new GameObject("UI preview camera");
        var camera = cameraObject.AddComponent<Camera>();
        camera.orthographic = true; camera.orthographicSize = .335f;
        camera.clearFlags = CameraClearFlags.SolidColor; camera.backgroundColor = C(8, 14, 22);
        camera.nearClipPlane = .1f; camera.farClipPlane = 2;
        camera.transform.SetPositionAndRotation(demo.panel.position - demo.panel.forward, demo.panel.rotation);
        var target = new RenderTexture(1600, 1200, 24, RenderTextureFormat.ARGB32);
        camera.targetTexture = target;
        try
        {
            Validate(ui);
            Capture(camera, target, Path.Combine(output, "hl2-panel-disconnected.png"));
            ui.Present("Connected", "ws://pc.example.invalid:8765", "Calibration loaded / verify physical alignment",
                "hl2ss initialized (streams require a receiver)", "Native QPC pose: hl2_spatial_locator", 3,
                "RIGHT HAND RAY", "Created cube to the right of your view.", true, true, true, false, null);
            Validate(ui);
            Capture(camera, target, Path.Combine(output, "hl2-panel-connected.png"));
            ui.Present("Connected", "ws://pc.example.invalid:8765", "Calibration loaded / verify physical alignment",
                "hl2ss initialized (streams require a receiver)", "Native QPC pose: hl2_spatial_locator", 3,
                "BUTTON: create", "Point at a button, then pinch with the same hand.", true, true, true, false, ui.buttons[1]);
            Validate(ui);
            Capture(camera, target, Path.Combine(output, "hl2-panel-hover.png"));
            string longValue = new string('W', 200) + "\nError details";
            ui.Present(longValue, longValue, longValue, longValue, longValue, 123456,
                longValue, longValue, false, false, false, true, null);
            Validate(ui);
            Capture(camera, target, Path.Combine(output, "hl2-panel-long-message.png"));
            Validate(ui);
            File.WriteAllText(Path.Combine(output, "long-message-displayed-text.txt"),
                string.Join("\n", Array.ConvertAll(ui.rows, row => row.text)) + "\nFeedback:\n" +
                string.Join("\n", Array.ConvertAll(ui.feedbackLines, row => row.text)));
            File.WriteAllText(Path.Combine(output, "validation.txt"), "PASS: saved scene compiled; disconnected, connected, hover and long-message layouts rendered; bounded text; four raycastable action/navigation buttons; decorative surfaces have no colliders. Preview uses example status values, not live hardware.\n");
        }
        finally
        {
            camera.targetTexture = null; RenderTexture.active = null;
            UnityEngine.Object.DestroyImmediate(target); UnityEngine.Object.DestroyImmediate(cameraObject);
        }
        // Preview examples must never be serialized as live device state.
        EditorSceneManager.OpenScene(ScenePath);
        Debug.Log("[HoloSync] Panel previews and layout validation: " + output);
    }

    private static void Capture(Camera camera, RenderTexture target, string path)
    {
        camera.Render(); RenderTexture.active = target;
        var image = new Texture2D(target.width, target.height, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0); image.Apply();
        File.WriteAllBytes(path, image.EncodeToPNG());
        UnityEngine.Object.DestroyImmediate(image); RenderTexture.active = null;
    }

    private static void Validate(HL2ControlPanel ui)
    {
        foreach (var row in ui.rows)
            if (row.text.Contains("\n") || row.GetComponent<Renderer>().localBounds.size.x > .549f)
                throw new Exception("Unbounded status row: " + row.text);
        foreach (var line in ui.feedbackLines)
        {
            Bounds bounds = line.GetComponent<Renderer>().localBounds;
            float bottom = line.transform.localPosition.y + bounds.min.y;
            if (bounds.size.x > .701f || bottom < -.120f)
                throw new Exception("Feedback overflows into the button row");
        }
        Collider[] colliders = ui.GetComponentsInChildren<Collider>();
        if (colliders.Length != 4) throw new Exception("Only the four action/navigation buttons may intercept panel rays");
        Physics.SyncTransforms();
        foreach (var button in ui.buttons)
        {
            Vector3 position = button.transform.position;
            var ray = new Ray(position - ui.transform.forward * .25f, ui.transform.forward);
            if (!Physics.Raycast(ray, out var hit, .3f) || hit.collider.GetComponent<HL2ActionButton>() != button)
                throw new Exception("Button cannot be selected: " + button.action);
            if (button.label.GetComponent<Renderer>().localBounds.size.x > .206f)
                throw new Exception("Button label overflows: " + button.action);
        }
    }
}
