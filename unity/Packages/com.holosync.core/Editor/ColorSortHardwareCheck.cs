using System;
using System.IO;
using System.Threading.Tasks;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace HoloSync.Editor
{
    /// <summary>Real C# transport against the explicitly synthetic localhost fixture.</summary>
    public static class ColorSortHardwareCheck
    {
        private static SharedSceneClient a, b;
        private static string result = "Not run";
        private static string output;
        private static int fixturePort = 18766;
        private static void ConfigureOutput()
        {
            output = "Artifacts/ColorSortCheck";
            string[] args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, "-holosyncTaskCheckOutput");
            if (index >= 0 && index + 1 < args.Length) output = args[index + 1];
            index = Array.IndexOf(args, "-holosyncTaskCheckPort");
            if (index >= 0 && index + 1 < args.Length) fixturePort = int.Parse(args[index + 1]);
            Directory.CreateDirectory(output);
        }
        public static void RunBatch()
        {
            ConfigureOutput();
            Run();
            EditorApplication.update += Finish;
        }
        // A build wrapper may call this without ending the Unity process.
        public static void RenderPreviewOnly()
        {
            ConfigureOutput();
            ColorSortBuildSetup.EnsurePanelShaders();
            var scene = EditorSceneManager.NewPreviewScene();
            try { Preview(scene); }
            finally { EditorSceneManager.ClosePreviewScene(scene); }
            File.WriteAllText(Path.Combine(output, "preview-result.txt"), "PASS: explicitly synthetic example; bounded rows, twelve ray targets, non-background rendered pixels. Not a live camera or headset capture.");
        }
        public static void RenderPreviewBatch()
        {
            try { RenderPreviewOnly(); EditorApplication.Exit(0); }
            catch (Exception ex) { Debug.LogError(ex); EditorApplication.Exit(1); }
        }
        private static void Finish()
        {
            if (result == "Running") return;
            EditorApplication.update -= Finish;
            File.WriteAllText(Path.Combine(output, "result.txt"), result);
            Debug.Log("[HoloSync task check] " + result);
            EditorApplication.Exit(result.StartsWith("PASS") ? 0 : 1);
        }
        private static void Require(bool value, string message) { if (!value) throw new Exception(message); }
        private static void Pump() { if (a != null) a.ProcessIncoming(); if (b != null) b.ProcessIncoming(); }
        private static async Task Until(Func<bool> condition)
        {
            DateTime deadline = DateTime.UtcNow.AddSeconds(10);
            while (!condition()) { if (DateTime.UtcNow > deadline) throw new TimeoutException("Task condition timed out"); await Task.Delay(20); }
        }
        private static ColorSortSnapshot Snapshot(string session = "fixture", long revision = 1, double observed = 10, double age = .1)
        {
            // Exercise real Unity JsonUtility field mapping, including the nested color dictionary.
            return JsonUtility.FromJson<ColorSortSnapshot>("{\"protocol_version\":1,\"type\":\"color_sort_snapshot\",\"color_sort_session_id\":\"" + session +
                "\",\"revision\":" + revision + ",\"frame_id\":\"workcell_z_up\",\"observed_at_s\":" + observed.ToString(System.Globalization.CultureInfo.InvariantCulture) +
                ",\"scene_age_s\":" + age.ToString(System.Globalization.CultureInfo.InvariantCulture) + ",\"scene_fresh\":true,\"fusion_audit\":{\"scene_max_age_s\":0.75}," +
                "\"progress\":{\"red\":1,\"green\":2,\"blue\":3},\"goal\":{\"red\":2,\"green\":3,\"blue\":4},\"tracks\":[],\"operations\":[]}");
        }
        private static void PureChecks()
        {
            ColorSortBuildSetup.EnsurePanelShaders();
            var state = new ColorSortState();
            Require(state.Accept(Snapshot(), 100), "Valid task JSON rejected");
            Require(state.Snapshot.progress.green == 2 && state.Snapshot.goal.blue == 4, "Color count dictionary was lost by JsonUtility");
            Require(state.Fresh(100.5), "Fresh state rejected");
            Require(!state.Fresh(100.66), "Silent old image stayed fresh");
            Require(state.Accept(Snapshot(), 100.7), "Repeated heartbeat rejected unexpectedly");
            Require(!state.Fresh(100.7) && state.Age(100.7) > .79, "Repeated capture refreshed old evidence");
            Require(!state.Accept(Snapshot(revision: 0), 100.8), "Backward revision accepted");
            Require(!state.Accept(Snapshot(revision: 2, observed: 9), 100.8), "Backward source capture accepted");
            Require(state.Accept(Snapshot(revision: 2, observed: 11, age: .02), 100.9) && state.Fresh(100.9), "Fresh new capture did not recover");
            int generation = state.Generation;
            Require(state.Accept(Snapshot("new-session", 0, 1), 101) && state.Generation > generation, "Server restart kept old action context");
            var absent = Snapshot(); absent.scene_fresh = false;
            Require(state.Accept(absent, 102) && !state.Fresh(102), "Unavailable cameras accepted");
            state.Clear(); Require(state.Snapshot == null && !state.Fresh(102), "Disconnect retained usable task state");

            string path = Path.Combine(output, "endpoint-override-test.json");
            File.WriteAllText(path, "{\"serverUri\":\"ws://test-0.example.invalid:8765\"}");
            var settings = DeviceEndpointOverride.Load(path, "ws://test-2.example.invalid:8765", "test-1.example.invalid", 42124);
            Require(settings.serverUri == "ws://test-0.example.invalid:8765" && settings.poseCollectorHost == "test-1.example.invalid" && settings.poseCollectorPort == 42124,
                "Partial endpoint override erased omitted defaults");
            foreach (string invalid in new[] { "{\"serverUri\":\"http://test-0.example.invalid:8765\"}", "{\"serverUri\":null}",
                "{\"poseCollectorPort\":0}", "{\"poseCollectorPort\":65536}", "null" })
            {
                File.WriteAllText(path, invalid); bool rejected = false;
                try { DeviceEndpointOverride.Load(path, "ws://test-0.example.invalid:8765", "test-0.example.invalid", 42123); }
                catch (Exception) { rejected = true; }
                Require(rejected, "Invalid endpoint override accepted: " + invalid);
            }
            File.Delete(path);
        }
        private static void Preview(Scene scene)
        {
            var go = new GameObject("Task panel preview - example data"); SceneManager.MoveGameObjectToScene(go, scene);
            var transport = go.AddComponent<SharedSceneClient>(); transport.deviceId = "human-a";
            typeof(SharedSceneClient).GetProperty("IsReady").GetSetMethod(true).Invoke(transport, new object[] { true });
            var client = ColorSortClient.Ensure(transport);
            var panel = ColorSortPanel.Create(go.transform, client);
            var cameraRow = panel.transform.Find("Row 0").GetComponent<TextMesh>();
            var waiting = Snapshot(observed: 0, age: 1e9);
            waiting.scene_fresh = false;
            Require(client.State.Accept(waiting, Time.realtimeSinceStartupAsDouble), "Startup snapshot rejected");
            panel.Refresh();
            Require(cameraRow.text == "CAMERAS: WAITING FOR FIRST FRAME", "Unmeasured frame age displayed at startup");
            var empty = Snapshot(observed: 0, age: .05);
            empty.fusion_audit.consumed_cohorts = 1;
            Require(client.State.Accept(empty, Time.realtimeSinceStartupAsDouble), "Empty first frame rejected");
            panel.Refresh();
            Require(cameraRow.text.StartsWith("CAMERAS: FRESH   age 0."), "First frame inherited startup age");
            var stale = Snapshot(observed: 0, age: 2);
            stale.scene_fresh = false;
            stale.fusion_audit.consumed_cohorts = 1;
            Require(client.State.Accept(stale, Time.realtimeSinceStartupAsDouble), "Stale frame rejected");
            panel.Refresh();
            Require(cameraRow.text.StartsWith("CAMERAS: STALE / WAIT   age 2."), "Measured stale age hidden");
            var snapshot = Snapshot();
            snapshot.operations = new[] {
                new ColorSortOperation { operation_id = "a", actor = "human-a", color = "red", status = "processing" },
                new ColorSortOperation { operation_id = "b", actor = "human-b", color = "green", status = "processing" } };
            typeof(ColorSortClient).GetMethod("Receive", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
                .Invoke(client, new object[] { JsonUtility.ToJson(snapshot) });
            panel.SetInteractionHint("EXAMPLE DATA | hand ray + pinch / left controller ray + trigger");
            panel.Refresh();
            Require(panel.GetComponentsInChildren<BoxCollider>().Length == 12, "Task panel needs twelve action hit targets");
            foreach (var text in panel.GetComponentsInChildren<TextMesh>())
            {
                Require(!text.text.Contains("\n"), "Unexpected wrapping in task UI");
                Require(text.GetComponent<Renderer>().localBounds.size.x <= .731f, "Text overflow: " + text.text);
            }
            Physics.SyncTransforms();
            foreach (var hit in panel.GetComponentsInChildren<BoxCollider>())
                Require(panel.Hover(new Ray(hit.transform.position - Vector3.forward, Vector3.forward)), "Task button inaccessible to a ray");
            var cameraObject = new GameObject("Preview camera"); SceneManager.MoveGameObjectToScene(cameraObject, scene);
            var camera = cameraObject.AddComponent<Camera>(); camera.cameraType = CameraType.Preview;
            camera.scene = scene;
            camera.overrideSceneCullingMask = EditorSceneManager.GetSceneCullingMask(scene);
            camera.transform.position = new Vector3(0, 0, -1); camera.transform.rotation = Quaternion.identity;
            camera.orthographic = true; camera.orthographicSize = .325f; camera.nearClipPlane = .1f; camera.farClipPlane = 2;
            camera.clearFlags = CameraClearFlags.SolidColor; camera.backgroundColor = new Color(.03f, .05f, .08f);
            var render = new RenderTexture(1600, 1200, 24); camera.targetTexture = render;
            var image = new Texture2D(1600, 1200, TextureFormat.RGB24, false);
            try
            {
                camera.Render(); RenderTexture.active = render; image.ReadPixels(new Rect(0, 0, 1600, 1200), 0, 0); image.Apply();
                int foreground = 0;
                foreach (var pixel in image.GetPixels32())
                    if (pixel.r > 60 || pixel.g > 60 || pixel.b > 90) foreground++;
                Require(foreground > image.width * image.height / 200, "Panel preview rendered only background; scene culling or shader failure");
                File.WriteAllBytes(Path.Combine(output, "task-panel-example.png"), image.EncodeToPNG());
            }
            finally
            {
                camera.targetTexture = null; RenderTexture.active = null;
                UnityEngine.Object.DestroyImmediate(image); UnityEngine.Object.DestroyImmediate(render);
                UnityEngine.Object.DestroyImmediate(cameraObject); UnityEngine.Object.DestroyImmediate(go);
            }
        }
        private static SharedSceneClient Make(string suffix, Scene scene)
        {
            var go = new GameObject("ColorSortNetworkCheck-" + suffix); SceneManager.MoveGameObjectToScene(go, scene);
            var client = go.AddComponent<SharedSceneClient>(); client.serverUri = "ws://127.0.0.1:" + fixturePort;
            client.deviceId = "unity-task-" + suffix + "-" + Guid.NewGuid().ToString("N").Substring(0, 8);
            return client;
        }
        private static ColorSortOperation Own(ColorSortClient client, string status)
        {
            if (client.Snapshot == null) return null;
            return Array.Find(client.Snapshot.operations, op => op.actor == client.Transport.deviceId && op.status == status);
        }
        private static async void Run()
        {
            result = "Running";
            Scene scene = EditorSceneManager.NewPreviewScene();
            try
            {
                PureChecks(); Preview(scene);
                a = Make("a", scene); b = Make("b", scene);
                var ca = ColorSortClient.Ensure(a); var cb = ColorSortClient.Ensure(b);
                EditorApplication.update += Pump;
                a.Connect(); b.Connect(); await Until(() => a.IsReady && b.IsReady);
                await a.RequestColorSortSnapshot(); await b.RequestColorSortSnapshot();
                await Until(() => ca.Fresh && cb.Fresh && ca.Snapshot.tracks.Length > 0);
                Require(ca.Snapshot.frame_id == "workcell_z_up", "Task frame was mislabelled as headset space");
                Require(await ca.StartColor("red"), "A start failed: " + ca.Feedback);
                await Until(() => Own(ca, "processing") != null && ca.Synchronized);
                Require(await cb.StartColor("red"), "Same-color concurrent B start failed: " + cb.Feedback);
                await Until(() => Own(cb, "processing") != null && cb.Synchronized);
                string first = Own(ca, "processing").operation_id;
                string trackId = ca.Snapshot.tracks[0].object_id;
                Require(await ca.MarkFailed(trackId), "Manual fail rejected: " + ca.Feedback);
                await Until(() => Array.Exists(cb.Snapshot.tracks, t => t.object_id == trackId && t.status == "fail") && ca.Synchronized);
                Require(await ca.End(first), "End rejected: " + ca.Feedback);
                await Until(() => Own(ca, "awaiting_review") != null && ca.Synchronized);
                Require(ca.Snapshot.progress.red == 0, "Human end fabricated success");
                Require(await ca.Review(first, false), "Review/cancel failed");
                await Until(() => Own(ca, "cancelled") != null && ca.Synchronized);
                Require(await ca.Recover(trackId), "Recovery request failed: " + ca.Feedback);
                await Until(() => Own(ca, "processing") != null && ca.Synchronized);
                string recovered = Own(ca, "processing").operation_id;
                Require(await ca.End(recovered), "Recovery end failed");
                await Until(() => Own(ca, "awaiting_review") != null && ca.Synchronized);
                Require(await ca.Review(recovered, false), "Recovery cancel failed");
                await Until(() => ca.Synchronized);

                foreach (var command in new[] {
                    new SceneCommand { type = "color_operation_start", color = "red", color_sort_session_id = "old-session" },
                    new SceneCommand { type = "color_observations", color_sort_session_id = ca.Snapshot.color_sort_session_id } })
                {
                    bool denied = false; try { await a.Command(command); } catch (InvalidOperationException) { denied = true; }
                    Require(denied && a.IsReady, "Session/input-channel guard did not reject without disconnecting");
                }
                string pending = Own(cb, "processing").operation_id;
                b.Disconnect(); Require(cb.Snapshot == null && !cb.Fresh, "Disconnect retained actionable task UI");
                await Task.Delay(250); b.Connect(); await Until(() => b.IsReady);
                await b.RequestColorSortSnapshot(); await Until(() => cb.Fresh && Own(cb, "processing") != null);
                Require(Own(cb, "processing").operation_id == pending, "Reconnect implicitly started/ended an operation");
                Require(await cb.End(pending), "B end failed");
                await Until(() => Own(cb, "awaiting_review") != null && cb.Synchronized);
                Require(await cb.Review(pending, false), "B cancel failed");
                result = "PASS: actual Unity C# WebSocket shared transport; both clients subscribe, same-color concurrent starts, selected-handle manual failure, end->review without false success, recovery, cancel, old-session rejection, headset observation injection rejection, disconnect/reconnect without command replay; JSON nested counts; stale/repeated/backward capture and session reset; partial endpoint override and invalid inputs; 12 ray targets and bounded example panel rendered. Synthetic fixture only; hardware not validated.";
            }
            catch (Exception ex) { result = "FAIL: " + ex; Debug.LogError(result); }
            finally
            {
                EditorApplication.update -= Pump;
                if (a != null) { a.Disconnect(); UnityEngine.Object.DestroyImmediate(a.gameObject); }
                if (b != null) { b.Disconnect(); UnityEngine.Object.DestroyImmediate(b.gameObject); }
                a = b = null; EditorSceneManager.ClosePreviewScene(scene);
            }
        }
    }
}
