using System;
using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>Editor-only checks of actual Quest adapter code; no hardware accuracy claim.</summary>
public static class QuestSpatialCheck
{
    public static string Result = "Not run";
    private static SharedSceneClient client;
    private const BindingFlags PrivateInstance = BindingFlags.Instance | BindingFlags.NonPublic;

    public static void RunBatch()
    {
        Run();
        EditorApplication.update += FinishBatch;
    }

    private static void FinishBatch()
    {
        if (Result == "Running") return;
        EditorApplication.update -= FinishBatch;
        Directory.CreateDirectory("Artifacts");
        File.WriteAllText("Artifacts/quest-spatial-check.txt", Result);
        EditorApplication.Exit(Result.StartsWith("PASS", StringComparison.Ordinal) ? 0 : 1);
    }

    private static void Pump() { if (client != null) client.ProcessIncoming(); }

    private static async Task Until(Func<bool> predicate)
    {
        DateTime deadline = DateTime.UtcNow.AddSeconds(10);
        while (!predicate())
        {
            if (DateTime.UtcNow >= deadline) throw new TimeoutException("Quest spatial check timed out");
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
            GameObject go = NewObject("Quest adapter check", preview);
            client = go.AddComponent<SharedSceneClient>();
            client.serverUri = "ws://127.0.0.1:18765";
            client.deviceId = "quest-guard-check-" + Guid.NewGuid().ToString("N");
            var demo = go.AddComponent<QuestSharedSpaceDemo>();
            demo.enabled = false; // Never run scene setup or controller polling in this check.
            demo.client = client;
            CheckGrabMapping(demo, preview);

            var registration = go.AddComponent<FileRegistrationProvider>();
            registration.enabled = false;
            // Synthetic test setup only. Hardware tracking gates are tested in core.
            typeof(FileRegistrationProvider).GetProperty("Status").GetSetMethod(true)
                .Invoke(registration, new object[] { RegistrationStatus.Valid });
            typeof(QuestSharedSpaceDemo).GetField("registration", PrivateInstance).SetValue(demo, registration);
            client.Disconnected += (Action)Delegate.CreateDelegate(typeof(Action), demo,
                typeof(QuestSharedSpaceDemo).GetMethod("OnDisconnected", PrivateInstance));
            EditorApplication.update += Pump;
            client.Connect();
            await Until(() => client.IsReady);

            MethodInfo send = typeof(QuestSharedSpaceDemo).GetMethod("SendCommand", PrivateInstance);
            // A positive control proves this is a successful actual command/ACK,
            // not a timeout being misclassified as rejection.
            var accepted = (Task<SceneMessage>)send.Invoke(demo, new object[] { CreateCommand() });
            SceneMessage response = await accepted;
            if (response.@object == null || string.IsNullOrEmpty(response.@object.object_id))
                throw new Exception("Expected a successful create acknowledgement");

            var stale = (Task<SceneMessage>)send.Invoke(demo, new object[] { CreateCommand() });
            registration.Invalidate("Test: registration changed after send, before reply processing");
            bool rejected = false;
            try { await stale; }
            catch (InvalidOperationException ex)
            {
                rejected = ex.Message.Contains("Tracking or registration changed");
            }
            if (!rejected || client.IsReady)
                throw new Exception("A stale registration command reply was accepted or its connection remained open");

            // A stale connection stamp also rejects independently of registration.
            registration.enabled = false;
            client.Connect();
            await Until(() => client.IsReady);
            MethodInfo capture = typeof(QuestSharedSpaceDemo).GetMethod("CaptureSpatialContext", PrivateInstance);
            object context = capture.Invoke(demo, null);
            typeof(QuestSharedSpaceDemo).GetMethod("OnDisconnected", PrivateInstance).Invoke(demo, null);
            bool generationRejected = false;
            try { typeof(QuestSharedSpaceDemo).GetMethod("EnsureSpatialContext", PrivateInstance).Invoke(demo, new[] { context }); }
            catch (TargetInvocationException ex) { generationRejected = ex.InnerException is InvalidOperationException; }
            if (!generationRejected) throw new Exception("Old connection generation was accepted");

            Result = "PASS: current-registration inverse grab mapping ignores stale visual root; actual WebSocket create ACK succeeds; in-flight registration change rejects ACK and disconnects; stale connection generation rejected. Editor MOCK only; hardware tracking remains unverified.";
            Debug.Log("[HoloSync] " + Result);
        }
        catch (Exception ex) { Result = "FAIL: " + ex; Debug.LogError("[HoloSync] " + Result); }
        finally
        {
            EditorApplication.update -= Pump;
            if (client != null) client.Disconnect();
            client = null;
            EditorSceneManager.ClosePreviewScene(preview);
        }
    }

    private static SceneCommand CreateCommand() => new SceneCommand {
        type = "create", pose = WirePose.FromUnity(Pose.identity, Vector3.one * .15f)
    };

    private static void CheckGrabMapping(QuestSharedSpaceDemo demo, Scene scene)
    {
        GameObject root = NewObject("Deliberately stale visual root", scene);
        root.SetActive(false);
        root.transform.SetPositionAndRotation(new Vector3(9, -7, 6), Quaternion.Euler(20, -35, 10));
        var provider = root.AddComponent<MockRegistrationProvider>();
        provider.globalOrigin = new Vector3(2, -.3f, 1);
        provider.globalEulerDegrees = new Vector3(0, 70, 0);
        var mapping = root.AddComponent<SharedSpaceRoot>();
        mapping.SetRegistrationProvider(provider);

        // Keep the view inactive: its OnEnable requires runtime scene wiring.
        GameObject viewObject = NewObject("Inactive view fixture", scene);
        viewObject.SetActive(false);
        var view = viewObject.AddComponent<SharedSceneView>();
        view.client = client;
        view.sharedRoot = root.transform;
        demo.sceneView = view;
        Pose expectedLocal = new Pose(new Vector3(.3f, 1.2f, .7f), Quaternion.Euler(15, 35, -5));
        Pose manipulation = new Pose(new Vector3(.1f, 1, .4f), Quaternion.Euler(5, 20, 0));
        Pose global = SpatialConversion.Compose(provider.GlobalFromLocal, expectedLocal);
        var state = new SharedObjectState { object_id = "test-object", pose = WirePose.FromUnity(global, Vector3.one) };
        MethodInfo calculate = typeof(QuestSharedSpaceDemo).GetMethod("ComputeGrabOffset", PrivateInstance);
        Pose offset = (Pose)calculate.Invoke(demo, new object[] { state, manipulation });
        Pose recovered = SpatialConversion.Compose(manipulation, offset);
        if (Vector3.Distance(recovered.position, expectedLocal.position) > .00001f ||
            Quaternion.Angle(recovered.rotation, expectedLocal.rotation) > .02f)
            throw new Exception("Grab offset used stale visual coordinates");
        if (Vector3.Distance(root.transform.position, new Vector3(9, -7, 6)) > .00001f)
            throw new Exception("Test accidentally updated the stale root before checking mapping");
    }

    private static GameObject NewObject(string name, Scene scene)
    {
        var result = new GameObject(name);
        SceneManager.MoveGameObjectToScene(result, scene);
        return result;
    }
}
