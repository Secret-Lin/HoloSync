using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace HoloSync.HL2.Editor
{
    /// <summary>Real selection/renderer code with injected backend and registration fixtures. No live devices.</summary>
    public static class HL2TrackGuidanceCheck
    {
        private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
        private static int assertions;
        private static string output;
        private static double UtcNow => (DateTime.UtcNow - new DateTime(1970, 1, 1)).TotalSeconds;
        private static void Require(bool value, string reason)
        { assertions++; if (!value) throw new Exception(reason); }
        private static void Close(Vector3 actual, Vector3 expected, string reason, float tolerance = .00002f)
        { Require(Vector3.Distance(actual, expected) < tolerance, reason + ": " + actual + " expected " + expected); }
        private static void Set(object target, string name, object value)
        {
            var field = target.GetType().GetField(name, Private);
            if (field != null) { field.SetValue(target, value); return; }
            var property = target.GetType().GetProperty(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (property == null || property.GetSetMethod(true) == null) throw new MissingMemberException(target.GetType().Name, name);
            property.GetSetMethod(true).Invoke(target, new[] { value });
        }
        private static object Call(object target, string name, params object[] args)
        {
            try { return target.GetType().GetMethod(name, Private).Invoke(target, args); }
            catch (TargetInvocationException ex) { throw ex.InnerException ?? ex; }
        }
        private static Transform Child(string name, Transform parent)
        { var go = new GameObject(name); go.transform.SetParent(parent, false); return go.transform; }
        private static WorkcellBridgeDocument Bridge(string session = "guidance-example") => new WorkcellBridgeDocument {
            schema_version = 1, source_frame = "workcell_z_up", target_frame = "ots_world", units = "m",
            source = "calibrated", quality_status = "accepted", calibration_id = "injected-example-not-measured",
            color_sort_session_id = session, expires_unix_seconds = UtcNow + 3600,
            ots_from_workcell = new RegistrationPose { position = new[] { 1f, 2f, 3f },
                rotation = new[] { .2f, -.3f, .1f, .92736184955f } }
        };
        private static ColorSortSnapshot Snapshot(int revision, string session = "guidance-example", double sceneAge = .01,
            double trackAge = .01, float offset = 0) => new ColorSortSnapshot {
            protocol_version = 1, type = "color_sort_snapshot", color_sort_session_id = session,
            frame_id = "workcell_z_up", revision = revision, observed_at_s = 1000 + revision,
            scene_age_s = sceneAge, scene_fresh = sceneAge <= .75,
            fusion_audit = new ColorSortFusionAudit { scene_max_age_s = .75 },
            goal = new ColorSortCounts { red = 2, green = 3, blue = 4 }, progress = new ColorSortCounts(),
            tracks = new[] {
                new ColorSortTrack { object_id = "cube-000001", color = "blue", status = "available",
                    position = new[] { .2f + offset, .3f, .4f }, quality = .9f, observation_age_s = trackAge },
                new ColorSortTrack { object_id = "cube-000002", color = "blue", status = "available",
                    position = new[] { .5f + offset, .3f, .4f }, quality = .9f, observation_age_s = trackAge }
            }, operations = new ColorSortOperation[0]
        };
        private static void Receive(ColorSortClient client, ColorSortSnapshot snapshot)
        { Call(client, "Receive", HL2LocalWorldCheck.LegacySnapshotJson(snapshot)); }
        private static void SelectNext(ColorSortPanel panel)
        {
            var button = panel.GetComponentsInChildren<BoxCollider>().Single(item => item.name == "Next track");
            Physics.SyncTransforms();
            Require(panel.TryActivate(new Ray(button.transform.position - button.transform.forward, button.transform.forward)),
                "Next track ray did not activate the real panel control");
        }
        private static void Hidden(HL2TrackGuidance guidance, string reason)
        {
            guidance.Refresh(true, true);
            Require(!guidance.Marker.Visible, reason + " kept a spatial marker visible");
            Require(!guidance.Marker.GetComponentsInChildren<Renderer>().Any(item => item.enabled), reason + " retained visible geometry");
        }
        private static void Reject(Action<WorkcellBridgeDocument> mutate, string reason)
        {
            var document = Bridge(); mutate(document);
            bool rejected = false;
            try { document.Validate("guidance-example", UtcNow); } catch (FormatException) { rejected = true; }
            Require(rejected, "Accepted invalid bridge: " + reason);
        }

        private static void CheckMathAndDocuments()
        {
            // These golden values were calculated independently in double precision
            // using SciPy rotation matrices: S * R_OW.T * (R_OC*p + t_OC - t_OW).
            // Neither the expected center nor expected direction calls Locate/Compose.
            var bridge = Bridge().Validate("guidance-example", UtcNow);
            var globalFromWorld = new Pose(new Vector3(-.5f, 1f, -.25f),
                new Quaternion(.1f, -.25f, .3f, .91515026089f));
            var located = WorkcellBridgeDocument.Locate(globalFromWorld, bridge, new[] { .2f, .3f, .4f });
            Close(located.position, new Vector3(-.1857603941f, -.0348932205f, -3.6973910629f), "Nonidentity bridge/device mapping differs from matrix baseline");
            Close(located.rotation * Vector3.up, new Vector3(-.9569957654f, -.0598176234f, -.2838678510f), "Marker +Y is not physical workcell +Z");
            Close(located.rotation * Vector3.forward, new Vector3(.0759405795f, .8927349689f, -.4441365822f), "Marker forward is not workcell +Y");
            Reject(doc => doc.schema_version = 2, "schema");
            Reject(doc => doc.source_frame = "ots_world", "source frame");
            Reject(doc => doc.target_frame = "workcell_z_up", "target frame");
            Reject(doc => doc.units = "mm", "units");
            Reject(doc => doc.source = "synthetic", "synthetic provenance");
            Reject(doc => doc.quality_status = "rejected", "quality");
            Reject(doc => doc.calibration_id = "", "missing calibration provenance");
            Reject(doc => doc.color_sort_session_id = "old-session", "session");
            Reject(doc => doc.expires_unix_seconds = UtcNow - 1, "expiry");
            Reject(doc => doc.expires_unix_seconds = double.PositiveInfinity, "nonfinite expiry");
            Reject(doc => doc.ots_from_workcell.position = new[] { float.NaN, 0f, 0f }, "nonfinite translation");
            Reject(doc => doc.ots_from_workcell.position = new[] { 21f, 0f, 0f }, "translation units/bounds");
            Reject(doc => doc.ots_from_workcell.rotation = new[] { 0f, 0f, 0f, 2f }, "nonunit quaternion");
            Reject(doc => doc.ots_from_workcell.rotation = new[] { 0f, float.NaN, 0f, 1f }, "nonfinite quaternion");
            Reject(doc => doc.ots_from_workcell.rotation = new[] { 0f, 0f, 1f }, "quaternion dimensions");
        }

        public static string Run()
        {
            assertions = 0;
            CheckMathAndDocuments();
            global::HoloSync.Editor.ColorSortBuildSetup.EnsurePanelShaders();
            var scene = EditorSceneManager.NewPreviewScene();
            GameObject root = null;
            var previewMaterials = new List<Material>();
            try
            {
                root = new GameObject("HL2 track guidance injected fixture"); root.SetActive(false);
                SceneManager.MoveGameObjectToScene(root, scene);
                var transport = root.AddComponent<SharedSceneClient>(); transport.enabled = false;
                transport.deviceId = "example-operator"; transport.serverUri = "ws://127.0.0.1:1";
                var client = ColorSortClient.Ensure(transport); client.enabled = false;
                var head = Child("Example head", root.transform); head.position = new Vector3(0, 1.1f, -1);
                var panel = ColorSortPanel.Create(Child("Task world anchor", root.transform), client);
                var registration = root.AddComponent<FileRegistrationProvider>(); registration.enabled = false;
                Set(registration, "Status", RegistrationStatus.Valid);
                Set(registration, "GlobalFromLocal", new Pose(new Vector3(-.5f, 1f, -.25f), new Quaternion(.1f, -.25f, .3f, .91515026089f)));
                var guidance = root.AddComponent<HL2TrackGuidance>();
                guidance.Initialize(panel, registration, head);
                Set(guidance, "nextFileCheck", float.PositiveInfinity); Set(guidance, "bridge", Bridge());
                root.SetActive(true); Set(transport, "IsReady", true); Set(transport, "Status", "Connected");
                int revision = 1;
                Receive(client, Snapshot(revision++)); panel.Refresh();
                Hidden(guidance, "No selected track");
                SelectNext(panel);
                Require(panel.SelectedTrackId == "cube-000001", "SelectedTrackId differs from real panel cycle");
                guidance.Refresh(true, true);
                Require(guidance.Marker.Visible, "Valid selected track did not display a marker: " + guidance.Status);
                Close(guidance.Marker.Center, new Vector3(-.1857603941f, -.0348932205f, -3.6973910629f), "Actual renderer did not use mapped center");
                Require(guidance.Marker.GetComponentsInChildren<TextMesh>().Single().text.Contains("cube-000001"), "Marker label does not match selected handle");
                Require(guidance.Marker.GetComponentsInChildren<Collider>(true).Length == 0, "Marker contains interaction colliders");
                Vector3 firstCenter = guidance.Marker.Center;
                SelectNext(panel); guidance.Refresh(true, true);
                Require(panel.SelectedTrackId == "cube-000002" && guidance.Marker.GetComponentsInChildren<TextMesh>().Single().text.Contains("cube-000002"), "Next track failed to retarget both panel and marker");
                Require(Vector3.Distance(firstCenter, guidance.Marker.Center) > .29f, "Second object's center was not used");

                Receive(client, Snapshot(revision++, offset: .17f)); panel.Refresh(); guidance.Refresh(true, true);
                var expected = WorkcellBridgeDocument.Locate(registration.GlobalFromLocal, Bridge().Validate("guidance-example", UtcNow), panel.SelectedTrack.position);
                Close(guidance.Marker.Center, expected.position, "Newest backend position was interpolated or delayed");
                var fixedCenter = guidance.Marker.Center; var fixedRotation = guidance.Marker.transform.rotation;
                head.position += new Vector3(.3f, -.1f, .2f); head.rotation = Quaternion.Euler(10, 25, 0);
                Call(guidance.Marker, "LateUpdate");
                Close(guidance.Marker.Center, fixedCenter, "Marker followed the head position");
                Require(Quaternion.Angle(guidance.Marker.transform.rotation, fixedRotation) < .001f, "Physical-up arrow rotated with head");
                guidance.enabled = false; guidance.Refresh(true, true);
                Require(!guidance.Marker.Visible, "Refresh resurrected a disabled guidance marker");
                guidance.enabled = true; guidance.Refresh(true, true);
                Require(guidance.Marker.Visible, "Re-enabled guidance did not recover a valid selection");
                var oldMarker = guidance.Marker; int oldMarkerId = oldMarker.GetInstanceID();
                guidance.Initialize(panel, registration, head);
                Require(oldMarker == null, "Reinitializing guidance leaked the previous marker root");
                Require(guidance.Marker != null && guidance.Marker.GetInstanceID() != oldMarkerId && !guidance.Marker.Visible,
                    "Reinitializing guidance did not create a fresh hidden marker");
                Set(guidance, "nextFileCheck", float.PositiveInfinity); Set(guidance, "bridge", Bridge());
                guidance.Refresh(true, true);
                Require(guidance.Marker.Visible, "Reinitialized guidance did not resume with explicit matching bridge");

                guidance.Refresh(false, true); Require(!guidance.Marker.Visible, "Folded task kept marker visible");
                guidance.Refresh(true, false); Require(!guidance.Marker.Visible && guidance.Status.Contains("tracking"), "Unavailable tracking kept marker visible");
                Set(registration, "Status", RegistrationStatus.Invalid); Hidden(guidance, "Invalid device registration");
                Set(registration, "Status", RegistrationStatus.Valid);
                Set(guidance, "bridge", null); Hidden(guidance, "Missing workcell bridge");
                var invalidBridge = Bridge(); invalidBridge.color_sort_session_id = "another-session";
                Set(guidance, "bridge", invalidBridge); Hidden(guidance, "Mismatched workcell bridge");
                invalidBridge = Bridge(); invalidBridge.expires_unix_seconds = UtcNow - 1;
                Set(guidance, "bridge", invalidBridge); Hidden(guidance, "Expired workcell bridge");
                Set(guidance, "bridge", Bridge());

                Receive(client, Snapshot(revision++, sceneAge: 1)); panel.Refresh(); Hidden(guidance, "Stale whole scene");
                Receive(client, Snapshot(revision++, trackAge: .80)); panel.Refresh(); Hidden(guidance, "Stale selected track in fresh scene");
                Require(guidance.Status.Contains("selected track stale"), "Individual track age was not independently checked");
                Receive(client, Snapshot(revision++, trackAge: .60)); panel.Refresh();
                var evaluation = Call(guidance, "Evaluate", true, true, client.State.ReceivedAt + .20, UtcNow, null, null) as string;
                Require(evaluation == "selected track stale", "Time since packet receipt failed to age a selected track");
                var repeated = Snapshot(revision++, trackAge: .60);
                double received = Time.realtimeSinceStartupAsDouble;
                Require(client.State.Accept(repeated, received - .20), "Duplicate-capture fixture initial state rejected");
                Require(client.State.Accept(repeated, received), "Duplicate-capture fixture repeat rejected");
                panel.Refresh();
                Require(client.Fresh, "Duplicate-capture fixture should have a fresh scene and stale individual track");
                Hidden(guidance, "Repeated old capture resetting selected-track age");
                Require(guidance.Status.Contains("selected track stale"), "Repeated old capture rejuvenated individual track age");

                var unsupported = Snapshot(revision++); unsupported.frame_id = "ots_world";
                Receive(client, unsupported); panel.Refresh(); Hidden(guidance, "Unexpected task coordinate frame");
                var disappeared = Snapshot(revision++); disappeared.tracks = new ColorSortTrack[0];
                Receive(client, disappeared); panel.Refresh(); Hidden(guidance, "Lost selected track");
                Require(panel.SelectedTrack == null, "Disappeared selected handle resolved to another track");

                Receive(client, Snapshot(revision++)); panel.Refresh(); guidance.Refresh(true, true);
                Require(guidance.Marker.Visible, "Valid fixture did not recover after rejected data");
                transport.Disconnect(); Hidden(guidance, "Disconnected transport");
                Require(panel.SelectedTrackId == null, "Disconnected generation retained old selection before panel refresh");
                Set(transport, "IsReady", true);
                Receive(client, Snapshot(1, session: "restarted-task"));
                Require(panel.SelectedTrackId == null && panel.SelectedTrack == null, "A restarted task reused same-ID selection before panel refresh");
                Require(!(bool)Call(panel, "Available", "fail"), "Old Mark FAIL selection stayed available before panel refresh in a restarted task");
                var failButton = panel.GetComponentsInChildren<BoxCollider>().Single(item => item.name == "Mark FAIL");
                string feedbackBefore = client.Feedback;
                Physics.SyncTransforms();
                Require(panel.TryActivate(new Ray(failButton.transform.position - failButton.transform.forward, failButton.transform.forward)),
                    "Disabled Mark FAIL control did not consume the test ray");
                Require(client.Feedback == feedbackBefore && !client.Busy, "Stale same-ID selection sent Mark FAIL before panel refresh");
                panel.Refresh(); Hidden(guidance, "New task without fresh selection");
                SelectNext(panel); Hidden(guidance, "Old bridge reused in new task session");
                Set(guidance, "bridge", Bridge("restarted-task")); guidance.Refresh(true, true);
                Require(guidance.Marker.Visible, "New session selection and matching bridge did not recover");

                RenderPreview(scene, root.transform, panel, client, guidance, registration, head, previewMaterials);
                return "PASS: " + assertions + " assertions. Real panel selection and marker; independent nonidentity coordinate baseline; workcell-up arrow; invalid bridge/context gating; scene and track freshness; disconnect/session reuse; direct backend position updates; head-independent center; collider-free rendering; bounded Unity preview with example data. No live devices or physical registration accuracy validated.";
            }
            finally
            {
                if (root != null) UnityEngine.Object.DestroyImmediate(root);
                foreach (var material in previewMaterials) if (material != null) UnityEngine.Object.DestroyImmediate(material);
                EditorSceneManager.ClosePreviewScene(scene);
            }
        }

        private static void RenderPreview(Scene scene, Transform root, ColorSortPanel panel, ColorSortClient client,
            HL2TrackGuidance guidance, FileRegistrationProvider registration, Transform head, List<Material> materials)
        {
            var sample = Snapshot(10, session: "restarted-task");
            sample.tracks = Enumerable.Range(1, 3).Select(i => new ColorSortTrack {
                object_id = "cube-00000" + i, color = "blue", status = "available", quality = .9f,
                position = new[] { (i - 2) * .16f, 0f, .82f }, observation_age_s = .01 }).ToArray();
            Receive(client, sample); panel.Refresh();
            SelectNext(panel); Require(panel.SelectedTrackId == "cube-000002", "Preview selected wrong example object");
            Set(registration, "GlobalFromLocal", Pose.identity);
            var bridge = Bridge("restarted-task"); bridge.ots_from_workcell = new RegistrationPose {
                position = new[] { 0f, 0f, 0f }, rotation = new[] { -.70710678119f, 0f, 0f, .70710678119f } };
            Set(guidance, "bridge", bridge);
            head.SetPositionAndRotation(new Vector3(0, 1.2f, -1.15f), Quaternion.LookRotation(new Vector3(0, .9f, 0) - new Vector3(0, 1.2f, -1.15f)));
            guidance.Refresh(true, true); Require(guidance.Marker.Visible, "Example marker failed to become visible");
            Close(guidance.Marker.Center, new Vector3(0, .82f, 0), "Example selected center mismatches workcell geometry");
            panel.gameObject.SetActive(false); // Only the independent locator and demonstration geometry are pictured.
            var art = Child("EXAMPLE workcell geometry - not perception input", root);
            Cube(art, "Reference tabletop", new Vector3(0, .765f, 0), new Vector3(.68f, .07f, .36f), new Color(.13f, .19f, .24f), materials);
            for (int i = 1; i <= 3; i++)
                Cube(art, "Example blue cube " + i, new Vector3((i - 2) * .16f, .82f, 0), Vector3.one * .04f, new Color(.10f, .38f, .86f), materials);
            var lamp = Child("Preview directional light", art).gameObject.AddComponent<Light>();
            lamp.type = LightType.Directional; lamp.intensity = 1.3f; lamp.transform.rotation = Quaternion.Euler(40, -30, 0);
            var camera = Child("Guidance preview camera", root).gameObject.AddComponent<Camera>();
            camera.cameraType = CameraType.Preview; camera.scene = scene;
            camera.overrideSceneCullingMask = EditorSceneManager.GetSceneCullingMask(scene);
            camera.transform.SetPositionAndRotation(head.position, head.rotation);
            camera.clearFlags = CameraClearFlags.SolidColor; camera.backgroundColor = new Color(.025f, .04f, .06f);
            camera.nearClipPlane = .1f; camera.farClipPlane = 5; camera.orthographic = true; camera.orthographicSize = .27f;
            const int width = 1600, height = 900;
            var render = new RenderTexture(width, height, 24); camera.targetTexture = render; camera.aspect = (float)width / height;
            var pixels = new Texture2D(width, height, TextureFormat.RGB24, false);
            var caption = Child("Example data caption", art).gameObject.AddComponent<TextMesh>();
            caption.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            caption.GetComponent<Renderer>().sharedMaterial = caption.font.material;
            caption.fontSize = 96; caption.anchor = TextAnchor.MiddleCenter; caption.color = new Color(.7f, .8f, .9f);
            caption.transform.position = new Vector3(0, 1.12f, .03f);
            caption.transform.rotation = Quaternion.LookRotation(caption.transform.position - head.position, Vector3.up);
            HL2ControlPanel.Fit(caption, "EXAMPLE SCENE | Selected backend handle: cube-000002", .76f, .018f);
            try
            {
                // Prime the camera-facing line geometry, then check actual baked
                // vertices: Unity's LineRenderer.bounds can include a 0.5 m pad.
                camera.Render();
                foreach (var renderer in art.GetComponentsInChildren<Renderer>().Concat(guidance.Marker.GetComponentsInChildren<Renderer>()))
                {
                    var line = renderer as LineRenderer;
                    if (line != null)
                    {
                        Require(!line.useWorldSpace, "Locator fixture expects local-space lines");
                        var mesh = new Mesh();
                        try
                        {
                            // False excludes the object's rotation/scale; vertices
                            // are mapped with this line's full local-to-world matrix.
                            line.BakeMesh(mesh, camera, false);
                            Require(mesh.vertexCount >= 4, "Locator line failed to produce visible mesh: " + line.name);
                            foreach (var vertex in mesh.vertices)
                            {
                                var world = line.transform.TransformPoint(vertex);
                                Require(HL2FistGeometry.Finite(world), "Locator mesh contains nonfinite vertices");
                                Inside(camera, world, line.name + " baked vertex");
                            }
                        }
                        finally { UnityEngine.Object.DestroyImmediate(mesh); }
                        continue;
                    }
                    var bounds = renderer.bounds;
                    for (int corner = 0; corner < 8; corner++)
                    {
                        var position = bounds.center + Vector3.Scale(bounds.extents, new Vector3(
                            (corner & 1) == 0 ? -1 : 1, (corner & 2) == 0 ? -1 : 1, (corner & 4) == 0 ? -1 : 1));
                        Inside(camera, position, renderer.name + " bounds=" + bounds);
                    }
                }
                camera.Render(); RenderTexture.active = render;
                pixels.ReadPixels(new Rect(0, 0, width, height), 0, 0); pixels.Apply();
                var image = pixels.GetPixels32(); var background = image[0];
                int nonblank = image.Count(pixel => Math.Abs(pixel.r - background.r) + Math.Abs(pixel.g - background.g) + Math.Abs(pixel.b - background.b) > 20);
                Require(nonblank > image.Length / 100, "Guidance preview is blank");
                File.WriteAllBytes(Path.Combine(output, "selected-track-example.png"), pixels.EncodeToPNG());
            }
            finally
            {
                camera.targetTexture = null; RenderTexture.active = null;
                UnityEngine.Object.DestroyImmediate(pixels); UnityEngine.Object.DestroyImmediate(render);
            }
        }
        private static void Inside(Camera camera, Vector3 world, string context)
        {
            var viewport = camera.WorldToViewportPoint(world);
            Require(viewport.z > 0 && viewport.x >= 0 && viewport.x <= 1 && viewport.y >= 0 && viewport.y <= 1,
                "Preview clips geometry: " + context + " viewport=" + viewport);
        }
        private static void Cube(Transform parent, string name, Vector3 position, Vector3 scale, Color color, List<Material> materials)
        {
            var cube = GameObject.CreatePrimitive(PrimitiveType.Cube); cube.name = name; cube.transform.SetParent(parent, false);
            cube.transform.SetPositionAndRotation(position, Quaternion.identity); cube.transform.localScale = scale;
            UnityEngine.Object.DestroyImmediate(cube.GetComponent<Collider>());
            var shader = Shader.Find("Standard") ?? Shader.Find("Unlit/Color");
            var material = new Material(shader) { color = color }; materials.Add(material);
            if (material.HasProperty("_Glossiness")) material.SetFloat("_Glossiness", .15f);
            cube.GetComponent<Renderer>().sharedMaterial = material;
        }

        public static void RunBatch()
        {
            output = "Artifacts/HL2TrackGuidance";
            string[] args = Environment.GetCommandLineArgs(); int index = Array.IndexOf(args, "-holosyncGuidanceOutput");
            if (index >= 0 && index + 1 < args.Length) output = args[index + 1];
            Directory.CreateDirectory(output);
            string result;
            try { result = Run(); } catch (Exception ex) { result = "FAIL: " + ex; }
            File.WriteAllText(Path.Combine(output, "track-guidance-check.txt"), result);
            Debug.Log(result); EditorApplication.Exit(result.StartsWith("PASS", StringComparison.Ordinal) ? 0 : 1);
        }
    }
}
