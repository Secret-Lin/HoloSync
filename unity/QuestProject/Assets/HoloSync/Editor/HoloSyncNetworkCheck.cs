using System;
using System.Threading.Tasks;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>Runs actual C# WebSocket/JSON exchange without entering the hardware scene.</summary>
public static class HoloSyncNetworkCheck
{
    public static string Result = "Not run";
    private static SharedSceneClient a, b;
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
            Result = "PASS: Unity C# WebSocket create, snapshot, lock conflict, transformed pose, release, reconnect, delete";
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
    private static SharedSceneClient Make(string suffix, Scene scene)
    {
        var go = new GameObject("HoloSyncNetworkCheck-" + suffix);
        SceneManager.MoveGameObjectToScene(go, scene);
        var client = go.AddComponent<SharedSceneClient>();
        client.serverUri = "ws://127.0.0.1:18765";
        client.deviceId = "unity-check-" + suffix + "-" + Guid.NewGuid().ToString("N");
        return client;
    }
}
