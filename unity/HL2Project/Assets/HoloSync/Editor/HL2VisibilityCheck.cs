using System;
using System.IO;
using System.Linq;
using System.Reflection;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.XR;

namespace HoloSync.HL2.Editor
{
    /// <summary>Actual HL2 UI routing with injected hand samples; no hardware or live server.</summary>
    public static class HL2VisibilityCheck
    {
        private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
        private static string output;
        private static void Require(bool value, string reason) { if (!value) throw new Exception(reason); }
        private static void Set(object target, string name, object value)
        {
            var field = target.GetType().GetField(name, Private);
            if (field != null) { field.SetValue(target, value); return; }
            var property = target.GetType().GetProperty(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (property == null || property.GetSetMethod(true) == null) throw new MissingMemberException(target.GetType().Name, name);
            property.GetSetMethod(true).Invoke(target, new[] { value });
        }
        private static object Get(object target, string name) => target.GetType().GetField(name, Private).GetValue(target);
        private static void Call(object target, string name, params object[] args)
        {
            try { target.GetType().GetMethod(name, Private).Invoke(target, args); }
            catch (TargetInvocationException ex) { throw ex.InnerException ?? ex; }
        }
        private static Transform Child(string name, Transform parent)
        {
            var go = new GameObject(name); go.transform.SetParent(parent, false); return go.transform;
        }
        private static TextMesh Label(string name, Transform parent)
        {
            var text = Child(name, parent).gameObject.AddComponent<TextMesh>();
            text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            text.GetComponent<Renderer>().sharedMaterial = text.font.material;
            text.fontSize = 96;
            return text;
        }
        private static void NoHands(HL2HandInput hands)
        {
            foreach (string name in new[] { "RightTracked", "RightRayAvailable", "RightPinching", "RightPinchDown",
                "LeftTracked", "LeftRayAvailable", "LeftPinching", "LeftPinchDown", "LeftFist", "LeftFistInProgress", "LeftFistToggle" })
                Set(hands, name, false);
        }
        private static void CheckPanelDrag(HL2CollaborationDemo demo, HL2HandInput hands, ColorSortPanel task)
        {
            var panel = demo.panel;
            Vector3 start = panel.position;
            Quaternion rotation = panel.rotation;
            var grab = panel.TransformPoint(new Vector3(.22f, .265f, -.014f));
            var aim = new Ray(grab - panel.forward, panel.forward);
            var delta = new Vector3(.16f, -.09f, .18f);
            NoHands(hands);
            Set(hands, "RightRayAvailable", true); Set(hands, "RightRay", aim);
            Set(hands, "RightPinchDown", true); Set(hands, "RightPinching", true);
            Call(demo, "ProcessHandInteraction");
            Require((bool)Get(demo, "draggingPanel") && Vector3.Distance(panel.position, start) < 1e-5f,
                "A title pinch failed to capture at the original grab point");
            var shifted = new Ray(aim.origin + delta, aim.direction);
            Set(hands, "RightPinchDown", false); Set(hands, "RightRay", shifted);
            Set(hands, "LeftRayAvailable", true); Set(hands, "LeftPinchDown", true);
            var mode = task.transform.Find("Shared scene");
            Set(hands, "LeftRay", new Ray(mode.position - panel.forward, panel.forward));
            Call(demo, "ProcessHandInteraction");
            Require(Vector3.Distance(panel.position, start + delta) < 1e-5f && Quaternion.Angle(panel.rotation, rotation) < .001f,
                "Dragging did not preserve ray depth, grab offset and panel rotation");
            Vector3 moved = panel.position;
            Set(hands, "RightRay", aim); Set(hands, "RightPinching", false);
            Call(demo, "ProcessHandInteraction");
            Require(!(bool)Get(demo, "draggingPanel") && Vector3.Distance(panel.position, moved) < 1e-5f,
                "Releasing the title did not leave it anchored");

            // Legacy input uses the same anchor and must give up capture on loss of the owning ray.
            Call(demo, "SetTaskMode", false); NoHands(hands);
            Set(hands, "LeftRayAvailable", true); Set(hands, "LeftRay", shifted);
            Set(hands, "LeftPinchDown", true); Set(hands, "LeftPinching", true);
            Call(demo, "ProcessHandInteraction");
            Require((bool)Get(demo, "draggingPanel"), "Legacy title did not accept the other hand");
            Set(hands, "LeftRayAvailable", false); Set(hands, "RightRayAvailable", true);
            Set(hands, "RightRay", aim); Set(hands, "RightPinchDown", true);
            Call(demo, "ProcessHandInteraction");
            Require(!(bool)Get(demo, "draggingPanel") && Vector3.Distance(panel.position, moved) < 1e-5f && !demo.pointer.enabled,
                "The other hand took over after loss of the dragging hand");
            NoHands(hands); demo.ToggleFullInterface();
            Set(hands, "RightRayAvailable", true); Set(hands, "RightPinchDown", true); Set(hands, "RightRay", shifted);
            Call(demo, "ProcessHandInteraction");
            Require(!(bool)Get(demo, "draggingPanel") && !demo.pointer.enabled, "Compact mode accepted a title drag");
            NoHands(hands); demo.ToggleFullInterface();
            Require(Vector3.Distance(panel.position, moved) < 1e-5f, "Expanding lost the manually placed anchor");
            panel.position = start;
        }
        private static ColorSortSnapshot Snapshot(int revision = 1, double age = .1, bool finished = false)
        {
            return new ColorSortSnapshot {
                protocol_version = 1, type = "color_sort_snapshot", color_sort_session_id = "visibility-example",
                frame_id = "workcell_z_up", revision = revision, observed_at_s = 100 + revision,
                scene_age_s = age, scene_fresh = age < .75, complete = finished,
                fusion_audit = new ColorSortFusionAudit { scene_max_age_s = .75 },
                goal = new ColorSortCounts { red = 2, green = 3, blue = 4 },
                progress = new ColorSortCounts { red = finished ? 2 : 1, green = finished ? 3 : 2, blue = finished ? 4 : 3 },
                tracks = new[] { new ColorSortTrack { object_id = "example-visible-handle", color = "blue", status = "fail", position = new[] { .5f, .1f, .8f }, quality = .9f } },
                operations = new[] {
                    new ColorSortOperation { operation_id = "example-a", actor = "human-a", color = "red", status = "processing" },
                    new ColorSortOperation { operation_id = "example-b", actor = "human-b", color = "green", status = "awaiting_review" }
                }
            };
        }
        private static void Receive(ColorSortClient client, ColorSortSnapshot snapshot) => Call(client, "Receive", JsonUtility.ToJson(snapshot));
        private static string Text(HL2CompactStatusPanel panel) => string.Join("\n", panel.GetComponentsInChildren<TextMesh>(true).Select(item => item.text));
        private static void ConfigureOutput()
        {
            output = "Artifacts/HL2UI";
            string[] args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, "-holosyncUiOutput");
            if (index >= 0 && index + 1 < args.Length) output = args[index + 1];
            Directory.CreateDirectory(output);
        }

        public static string Run()
        {
            ConfigureOutput();
            global::HoloSync.Editor.ColorSortBuildSetup.EnsurePanelShaders();
            var scene = EditorSceneManager.NewPreviewScene();
            GameObject root = null;
            try
            {
                root = new GameObject("HL2 visibility check - synthetic inputs");
                root.SetActive(false); SceneManager.MoveGameObjectToScene(root, scene);
                var transport = root.AddComponent<SharedSceneClient>(); transport.enabled = false;
                transport.deviceId = "human-a"; transport.serverUri = "ws://127.0.0.1:1";
                var view = root.AddComponent<SharedSceneView>(); view.enabled = false; view.client = transport;
                view.sharedRoot = Child("Shared space", root.transform);
                var hands = root.AddComponent<HL2HandInput>(); hands.enabled = false;
                var sensors = root.AddComponent<HL2SensorService>(); sensors.enabled = false;
                var demo = root.AddComponent<HL2CollaborationDemo>(); demo.enabled = false;
                demo.client = transport; demo.view = view; demo.hands = hands; demo.sensors = sensors;
                demo.head = Child("Head", root.transform); demo.head.localPosition = new Vector3(0, 0, -1);
                demo.panel = Child("World anchor", root.transform);
                var oldInterface = Child("Interface", demo.panel);
                demo.controlPanel = demo.panel.gameObject.AddComponent<HL2ControlPanel>();
                demo.controlPanel.rows = Enumerable.Range(0, 6).Select(i => Label("Legacy row " + i, oldInterface)).ToArray();
                demo.controlPanel.feedbackLines = new[] { Label("Legacy feedback 0", oldInterface), Label("Legacy feedback 1", oldInterface) };
                demo.controlPanel.buttons = new HL2ActionButton[0];
                demo.pointer = Child("Pointer", root.transform).gameObject.AddComponent<LineRenderer>();
                demo.pointer.positionCount = 2; demo.pointer.enabled = false;
                var color = ColorSortClient.Ensure(transport); color.enabled = false;
                var task = ColorSortPanel.Create(demo.panel, color);
                task.SetInteractionHint("EXAMPLE DATA | open LEFT hand, then hold fist to fold");
                var compact = HL2CompactStatusPanel.Create(demo.panel, color);
                Set(demo, "taskPanel", task); Set(demo, "compactPanel", compact);
                root.SetActive(true);
                Set(transport, "IsReady", true); Set(transport, "Status", "Connected");
                Receive(color, Snapshot());
                Call(demo, "SetTaskMode", true);
                NoHands(hands);
                int buttonEvents = 0;
                task.ModeSwitch += () => buttonEvents++;
                var modeTarget = task.GetComponentsInChildren<BoxCollider>().First(collider => collider.name == "Shared scene");
                demo.head.rotation = Quaternion.LookRotation(modeTarget.transform.position - demo.head.position);
                // Deliberately stale pinch bits: no current hand ray may select the gaze target.
                Set(hands, "RightPinchDown", true); Set(hands, "LeftPinchDown", true);
                demo.pointer.enabled = true;
                Call(demo, "ProcessHandInteraction");
                Require(!demo.pointer.enabled && buttonEvents == 0, "No-hand input fell back to head aim or clicked a task button");

                var ray = new Ray(modeTarget.transform.position - Vector3.forward, Vector3.forward);
                const InputTrackingState pose = InputTrackingState.Position | InputTrackingState.Rotation;
                Quaternion sideways = Quaternion.Euler(0, 50, 0);
                Require(HL2HandInput.TryAimRay(true, pose, ray.origin, sideways, out var aim)
                    && Vector3.Distance(aim.origin, ray.origin) < 1e-5f
                    && Vector3.Angle(aim.direction, sideways * Vector3.forward) < .01f,
                    "Did not preserve the runtime aim pose");
                Require(!HL2HandInput.TryAimRay(false, pose, ray.origin, sideways, out _)
                    && !HL2HandInput.TryAimRay(true, InputTrackingState.Position, ray.origin, sideways, out _)
                    && !HL2HandInput.TryAimRay(true, InputTrackingState.Rotation, ray.origin, sideways, out _)
                    && !HL2HandInput.TryAimRay(true, pose, ray.origin, default, out _),
                    "Invalid or partially tracked aim pose produced a ray");
                NoHands(hands); Set(hands, "RightTracked", true); Set(hands, "RightRayAvailable", true); Set(hands, "RightRay", ray);
                Physics.SyncTransforms(); Call(demo, "ProcessHandInteraction");
                Require(demo.pointer.enabled, "Tracked right hand did not restore its ray");
                Require(Vector3.Distance(demo.pointer.GetPosition(0), ray.origin + ray.direction * .15f) < .00001f, "Ray origin did not come from the tracked right hand");
                var miss = new Ray(ray.origin + Vector3.right * 2, ray.direction);
                Set(hands, "RightRay", miss); Set(hands, "LeftRayAvailable", true); Set(hands, "LeftRay", ray);
                Set(hands, "LeftPinchDown", true); Call(demo, "ProcessHandInteraction");
                Require(Vector3.Distance(demo.pointer.GetPosition(0), miss.GetPoint(.15f)) < 1e-5f && buttonEvents == 0,
                    "Opposite hand took over the pointer or clicked when its ray crossed a button");
                NoHands(hands); Set(hands, "LeftTracked", true); Set(hands, "LeftRayAvailable", true); Set(hands, "LeftRay", ray);
                Call(demo, "ProcessHandInteraction"); Require(demo.pointer.enabled, "Tracked left hand did not restore its ray");
                Set(hands, "RightRayAvailable", true); Set(hands, "RightRay", miss);
                Call(demo, "ProcessHandInteraction");
                Require(Vector3.Distance(demo.pointer.GetPosition(0), ray.GetPoint(.15f)) < 1e-5f,
                    "A reappearing right hand pulled the pointer away from the active left hand");
                NoHands(hands); Call(demo, "ProcessHandInteraction"); Require(!demo.pointer.enabled, "Last hand ray remained visible after hand loss");

                Set(hands, "RightTracked", true); Set(hands, "RightRayAvailable", true); Set(hands, "RightRay", ray); Set(hands, "RightPinchDown", true);
                Set(hands, "LeftFistInProgress", true);
                Call(demo, "ProcessHandInteraction");
                Require(!demo.pointer.enabled && buttonEvents == 0 && demo.FullInterfaceVisible, "Fist gesture also activated a task button or changed mode without a pulse");
                Set(hands, "LeftFistToggle", true); Call(demo, "ProcessHandInteraction");
                Require(!demo.FullInterfaceVisible, "Fist-toggle pulse did not fold the full UI");
                Set(hands, "LeftFistToggle", false); Call(demo, "ProcessHandInteraction");
                Require(!demo.FullInterfaceVisible, "Held fist without a new pulse toggled repeatedly");
                Require(!task.gameObject.activeSelf && !oldInterface.gameObject.activeSelf && compact.gameObject.activeSelf, "Folded view did not exclusively show the compact status");
                Require(demo.panel.GetComponentsInChildren<Collider>().Length == 0, "Folded UI retained an active button collider");
                Require(!demo.pointer.enabled && !task.TryActivate(ray) && buttonEvents == 0, "Hidden task buttons still accepted input");

                compact.Refresh(); Require(Text(compact).Contains("LIVE") && Text(compact).Contains("FAIL 1"), "Compact UI omitted live/error state");
                Receive(color, Snapshot(2, finished: true)); compact.Refresh();
                Require(Text(compact).Contains("R 2 / 2") && Text(compact).Contains("COMPLETE"), "Compact UI stopped receiving backend progress while the full panel was hidden");
                Receive(color, Snapshot(3, age: 1)); compact.Refresh();
                Require(Text(compact).Contains("STALE") && Text(compact).Contains("[OLD]"), "Compact UI presented stale counts as live");
                transport.Disconnect(); compact.Refresh();
                Require(Text(compact).Contains("DISCONNECTED") && !Text(compact).Contains("R 2 / 2"), "Disconnect retained authoritative-looking old compact counts");
                Set(transport, "IsReady", true); Set(transport, "Status", "Connected"); Receive(color, Snapshot(4));

                NoHands(hands); demo.ToggleFullInterface();
                Require(demo.FullInterfaceVisible && task.gameObject.activeSelf && !compact.gameObject.activeSelf, "Expand did not restore the task main screen");
                Set(demo, "held", new SharedObjectState { object_id = "test-held" }); demo.ToggleFullInterface();
                Require(demo.FullInterfaceVisible, "Folding stranded a held virtual object"); Set(demo, "held", null);
                Set(demo, "busy", true); demo.ToggleFullInterface(); Require(demo.FullInterfaceVisible, "Busy spatial command allowed folding"); Set(demo, "busy", false);
                Call(demo, "SetTaskMode", false);
                Require(oldInterface.gameObject.activeSelf && !task.gameObject.activeSelf, "Legacy mode fixture failed");
                NoHands(hands); Call(demo, "ProcessHandInteraction");
                Require(!demo.pointer.enabled && demo.controlPanel.rows[5].text.Contains("NO HAND RAY"), "Legacy no-hand path failed to refresh status without drawing a ray");
                Vector3 anchorPosition = demo.panel.position; Quaternion anchorRotation = demo.panel.rotation;
                demo.ToggleFullInterface(); demo.ToggleFullInterface();
                Require((bool)Get(demo, "taskMode") && task.gameObject.activeSelf, "Expanding from legacy mode did not return to the color-task main screen");
                Require(Vector3.Distance(anchorPosition, demo.panel.position) < 1e-6f && Quaternion.Angle(anchorRotation, demo.panel.rotation) < .001f, "Visibility switch unexpectedly relocated the world anchor");

                CheckPanelDrag(demo, hands, task);
                Require(buttonEvents == 0, "A title gesture also activated a task button");
                Receive(color, Snapshot(5)); task.Refresh();
                Render(scene, demo.panel, "main-example.png", 0, .325f);
                demo.ToggleFullInterface(); Receive(color, Snapshot(6)); compact.Refresh();
                foreach (var label in compact.GetComponentsInChildren<TextMesh>())
                {
                    Require(!label.text.Contains("\n"), "Compact text unexpectedly wrapped");
                    Require(label.GetComponent<Renderer>().localBounds.size.x <= .481f, "Compact text overflow: " + label.text);
                }
                Require(compact.GetComponentsInChildren<Collider>(true).Length == 0, "Compact panel must not contain interactive colliders");
                Render(scene, demo.panel, "compact-same-view-example.png", 0, .325f);
                Render(scene, demo.panel, "compact-detail-example.png", -.20f, .12f, 640);
                return "PASS: actual HL2 hand-input routing with injected samples; no-head fallback in task and legacy modes; valid left/right ray recovery; fist priority and single pulse; folded controls disabled; live/stale/disconnected compact updates; held/busy folding guards; title drag in both full panels, translation in depth, release, owner loss, compact exclusion and preserved anchor; bounded collider-free compact panel and nonblank example renders. No hardware or live transport validation.";
            }
            catch (Exception ex) { return "FAIL: " + ex; }
            finally
            {
                if (root != null) UnityEngine.Object.DestroyImmediate(root);
                EditorSceneManager.ClosePreviewScene(scene);
            }
        }

        private static void Render(Scene scene, Transform anchor, string name, float centerY, float size, int height = 1200)
        {
            var go = new GameObject("HL2 status preview camera"); SceneManager.MoveGameObjectToScene(go, scene);
            var camera = go.AddComponent<Camera>(); camera.cameraType = CameraType.Preview; camera.scene = scene;
            camera.overrideSceneCullingMask = EditorSceneManager.GetSceneCullingMask(scene);
            camera.transform.SetPositionAndRotation(anchor.TransformPoint(new Vector3(0, centerY, -1)), anchor.rotation);
            camera.orthographic = true; camera.orthographicSize = size; camera.nearClipPlane = .1f; camera.farClipPlane = 2;
            camera.clearFlags = CameraClearFlags.SolidColor; camera.backgroundColor = new Color(.03f, .05f, .08f);
            var render = new RenderTexture(1600, height, 24); camera.targetTexture = render;
            camera.aspect = 1600f / height;
            var texture = new Texture2D(1600, height, TextureFormat.RGB24, false);
            try
            {
                foreach (var renderer in anchor.GetComponentsInChildren<Renderer>())
                {
                    var bounds = renderer.bounds;
                    for (int corner = 0; corner < 8; corner++)
                    {
                        var position = bounds.center + Vector3.Scale(bounds.extents, new Vector3(
                            (corner & 1) == 0 ? -1 : 1, (corner & 2) == 0 ? -1 : 1, (corner & 4) == 0 ? -1 : 1));
                        var viewport = camera.WorldToViewportPoint(position);
                        Require(viewport.z > 0 && viewport.x >= 0 && viewport.x <= 1 && viewport.y >= 0 && viewport.y <= 1,
                            "Preview clips visible content: " + name + " / " + renderer.name);
                    }
                }
                camera.Render(); RenderTexture.active = render; texture.ReadPixels(new Rect(0, 0, 1600, height), 0, 0); texture.Apply();
                var pixels = texture.GetPixels32(); var background = pixels[0];
                int foreground = pixels.Count(pixel => Math.Abs(pixel.r - background.r) + Math.Abs(pixel.g - background.g) + Math.Abs(pixel.b - background.b) > 20);
                Require(foreground > pixels.Length / 200, "Preview is blank: " + name);
                File.WriteAllBytes(Path.Combine(output, name), texture.EncodeToPNG());
            }
            finally
            {
                camera.targetTexture = null; RenderTexture.active = null;
                UnityEngine.Object.DestroyImmediate(texture); UnityEngine.Object.DestroyImmediate(render); UnityEngine.Object.DestroyImmediate(go);
            }
        }

        public static void RunBatch()
        {
            ConfigureOutput();
            string gesture;
            try { gesture = HL2FistCheck.Run(); }
            catch (Exception ex) { gesture = "FAIL: " + ex; }
            File.WriteAllText(Path.Combine(output, "hand-input-check.txt"), gesture);
            string result = Run(); File.WriteAllText(Path.Combine(output, "visibility-check.txt"), result);
            Debug.Log(gesture); Debug.Log(result);
            EditorApplication.Exit(gesture.StartsWith("PASS", StringComparison.Ordinal) && result.StartsWith("PASS", StringComparison.Ordinal) ? 0 : 1);
        }
    }
}
