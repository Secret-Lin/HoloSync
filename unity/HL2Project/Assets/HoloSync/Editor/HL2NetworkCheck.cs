using System;
using System.Threading.Tasks;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>Runs actual C# WebSocket/JSON exchange without entering the hardware scene.</summary>
public static class HL2NetworkCheck
{
    public static string Result = "Not run";
    private static SharedSceneClient a, b;
    public static void RunBatch()
    {
        Run();
        EditorApplication.update += FinishBatch;
    }
    private static void FinishBatch()
    {
        if (Result == "Running") return;
        EditorApplication.update -= FinishBatch;
        System.IO.Directory.CreateDirectory("Artifacts");
        System.IO.File.WriteAllText("Artifacts/network-check.txt", Result);
        EditorApplication.Exit(Result.StartsWith("PASS") ? 0 : 1);
    }
    private static void Pump()
    {
        if (a != null) a.ProcessIncoming();
        if (b != null) b.ProcessIncoming();
    }
    private static async Task Until(Func<bool> condition)
    {
        var deadline = DateTime.UtcNow.AddSeconds(10);
        while (!condition())
        {
            if (DateTime.UtcNow > deadline) throw new TimeoutException("Unity network check timed out");
            await Task.Delay(20);
        }
    }
    public static async void Run()
    {
        if (Result == "Running") return;
        Result = "Running";
        Scene preview = EditorSceneManager.NewPreviewScene();
        try
        {
            var doc = JsonUtility.FromJson<RegistrationDocument>(System.IO.File.ReadAllText("Assets/StreamingAssets/registration.json"));
            doc.Validate("hl2", "demo-world", 100, true);
            doc.global_from_local.position = new float[] { 1, 2, 3 };
            doc.global_from_local.rotation = new float[] { 0, .70710678f, 0, .70710678f };
            Pose registrationPose = doc.Validate("hl2", "demo-world", 100, true);
            if (Vector3.Distance(registrationPose.position, new Vector3(1, 2, -3)) > .00001f ||
                Vector3.Distance(registrationPose.rotation * Vector3.right, Vector3.forward) > .00001f)
                throw new Exception("Registration protocol/Unity axes mismatch");
            bool rejected = false;
            try { doc.Validate("hl2", "reset-world", 100, true); } catch (FormatException) { rejected = true; }
            if (!rejected) throw new Exception("World mismatch accepted");
            rejected = false;
            try { doc.Validate("hl2", "demo-world", 100, false, "test_head"); } catch (FormatException) { rejected = true; }
            if (!rejected) throw new Exception("Synthetic registration accepted when disabled");
            doc.source = "calibrated"; doc.expires_unix_seconds = 99;
            doc.quality_status = "accepted"; doc.calibration_id = "test-calibration"; doc.pose_frame_id = "test_head";
            rejected = false;
            try { doc.Validate("hl2", "demo-world", 100, false, "test_head"); } catch (FormatException) { rejected = true; }
            if (!rejected) throw new Exception("Expired registration accepted");
            doc.expires_unix_seconds = 101;
            doc.quality_status = null;
            rejected = false;
            try { doc.Validate("hl2", "demo-world", 100, false, "test_head"); } catch (FormatException) { rejected = true; }
            if (!rejected) throw new Exception("Legacy calibration without quality/provenance accepted");
            doc.quality_status = "accepted"; doc.calibration_id = "test-calibration"; doc.pose_frame_id = "test_head";
            doc.Validate("hl2", "demo-world", 100, false, "test_head");
            rejected = false;
            try { doc.Validate("hl2", "demo-world", 100, false, "different_head_frame"); } catch (FormatException) { rejected = true; }
            if (!rejected) throw new Exception("Different pose-frame registration accepted");
            doc.quality_status = "rejected";
            rejected = false;
            try { doc.Validate("hl2", "demo-world", 100, false, "test_head"); } catch (FormatException) { rejected = true; }
            if (!rejected) throw new Exception("Quality-rejected calibration accepted");
            var conversionObject = new GameObject("Current registration check");
            SceneManager.MoveGameObjectToScene(conversionObject, preview);
            var current = conversionObject.AddComponent<MockRegistrationProvider>();
            current.globalOrigin = new Vector3(2, 0, 0); current.globalEulerDegrees = new Vector3(0, 90, 0);
            var mapping = conversionObject.AddComponent<SharedSpaceRoot>();
            mapping.SetRegistrationProvider(current);
            if (!mapping.TryMapLocalToGlobal(new Pose(Vector3.forward, Quaternion.identity), out Pose mapped) ||
                Vector3.Distance(mapped.position, new Vector3(3, 0, 0)) > .00001f)
                throw new Exception("Input conversion used a stale visual root instead of the current registration");
            a = Make("a", preview); b = Make("b", preview);
            SceneMessage observed = null;
            b.SnapshotReceived += snapshot => observed = snapshot;
            EditorApplication.update += Pump;
            a.Connect(); b.Connect();
            await Until(() => a.IsReady && b.IsReady);
            var created = await a.Command(new SceneCommand { type = "create",
                pose = WirePose.FromUnity(new Pose(new Vector3(1, 0, 3), Quaternion.identity), Vector3.one * .15f) });
            string id = created.@object.object_id;
            await Until(() => observed != null && Array.Exists(observed.objects, obj => obj.object_id == id));
            var acquired = await b.Command(new SceneCommand { type = "acquire", object_id = id, expected_revision = 1 });
            bool denied = false;
            try { await a.Command(new SceneCommand { type = "acquire", object_id = id, expected_revision = acquired.@object.revision }); }
            catch (InvalidOperationException) { denied = true; }
            if (!denied) throw new Exception("Concurrent grab should be rejected");
            Pose globalFromB = new Pose(new Vector3(2, 0, 0), Quaternion.Euler(0, 90, 0));
            Pose expected = SpatialConversion.Compose(globalFromB, new Pose(new Vector3(0, 0, 1), Quaternion.Euler(0, 30, 0)));
            var updated = await b.Command(new SceneCommand { type = "update", object_id = id,
                expected_revision = acquired.@object.revision, pose = WirePose.FromUnity(expected, Vector3.one * .15f) });
            Pose received = updated.@object.pose.ToUnity();
            if (Vector3.Distance(expected.position, received.position) > .00001f || Quaternion.Angle(expected.rotation, received.rotation) > .01f)
                throw new Exception("Coordinate conversion mismatch");
            var released = await b.Command(new SceneCommand { type = "release", object_id = id, expected_revision = updated.@object.revision });
            b.Disconnect();
            await Task.Delay(250);
            observed = null; b.Connect();
            await Until(() => b.IsReady && observed != null);
            if (!Array.Exists(observed.objects, obj => obj.object_id == id)) throw new Exception("Reconnect lost scene");
            var locked = await b.Command(new SceneCommand { type = "acquire", object_id = id, expected_revision = released.@object.revision });
            await b.Command(new SceneCommand { type = "delete", object_id = id, expected_revision = locked.@object.revision });
            await Until(() => !Array.Exists(observed.objects, obj => obj.object_id == id));
            await RejectReplyFromChangedRegistration(preview);
            Result = "PASS: registration JSON, axis conversion, world/pose-frame mismatch, synthetic rejection, expiry, quality/provenance gates; Unity C# WebSocket create, snapshot, lock conflict, transformed pose, release, reconnect, delete; in-flight registration invalidation rejects reply and disconnects";
            Debug.Log("[HoloSync] " + Result);
        }
        catch (Exception ex) { Result = "FAIL: " + ex; Debug.LogError("[HoloSync] " + Result); }
        finally
        {
            EditorApplication.update -= Pump;
            if (a != null) { a.Disconnect(); UnityEngine.Object.DestroyImmediate(a.gameObject); }
            if (b != null) { b.Disconnect(); UnityEngine.Object.DestroyImmediate(b.gameObject); }
            a = b = null;
            EditorSceneManager.ClosePreviewScene(preview);
        }
    }
    private static async Task RejectReplyFromChangedRegistration(Scene preview)
    {
        var go = new GameObject("Registration epoch interaction check");
        SceneManager.MoveGameObjectToScene(go, preview);
        var registration = go.AddComponent<FileRegistrationProvider>();
        // Test-only setup: no file/scene or physical tracking is presented as valid evidence.
        typeof(FileRegistrationProvider).GetProperty("Status").GetSetMethod(true)
            .Invoke(registration, new object[] { RegistrationStatus.Valid });
        var demo = go.AddComponent<HoloSync.HL2.HL2CollaborationDemo>();
        demo.client = a;
        demo.registration = registration;
        var method = typeof(HoloSync.HL2.HL2CollaborationDemo).GetMethod("SendCommand",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        var pending = (Task<SceneMessage>)method.Invoke(demo, new object[] { new SceneCommand {
            type = "create", pose = WirePose.FromUnity(Pose.identity, Vector3.one * .15f) } });
        // Mutate the spatial context after sending and before processing the reply.
        registration.Invalidate("test registration changed while command pending");
        bool rejected = false;
        try { await pending; } catch (InvalidOperationException) { rejected = true; }
        if (!rejected || a.IsReady) throw new Exception("Old reply survived registration invalidation");
        UnityEngine.Object.DestroyImmediate(go);
    }
    private static SharedSceneClient Make(string suffix, Scene scene)
    {
        var go = new GameObject("HL2NetworkCheck-" + suffix);
        SceneManager.MoveGameObjectToScene(go, scene);
        var client = go.AddComponent<SharedSceneClient>();
        client.serverUri = "ws://127.0.0.1:18765";
        client.deviceId = "unity-check-" + suffix + "-" + Guid.NewGuid().ToString("N");
        return client;
    }
}
