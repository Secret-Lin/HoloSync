using System;
using System.Reflection;
using HoloSync;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class QuestTaskPanelCheck
{
    private const BindingFlags PrivateInstance = BindingFlags.Instance | BindingFlags.NonPublic;

    public static void RunBatch()
    {
        try
        {
            CheckPanel();
            CheckSavedScene();
            QuestStack9Check.Run();
            Debug.Log("PASS: Quest task title drag, compact/expand without a backend, A recall, Stack9-only startup, and active camera.");
            bool hasGraphics = SystemInfo.graphicsDeviceType != UnityEngine.Rendering.GraphicsDeviceType.Null;
            Debug.Log(QuestTrackMarkerCheck.Run(hasGraphics));
            if (hasGraphics)
                QuestMeasuredDepthCheck.Run();
            Debug.Log("PASS: Quest workspace task panel and registered selected-track marker checks.");
            EditorApplication.Exit(0);
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    private static void CheckPanel()
    {
        GameObject root = new GameObject("Quest task panel fixture");
        try
        {
            var demo = root.AddComponent<QuestSharedSpaceDemo>();
            Transform dock = new GameObject("right controller").transform;
            dock.SetParent(root.transform, false);
            var legacy = new GameObject("shared panel").AddComponent<QuestControlPanel>();
            legacy.transform.SetParent(dock, false);
            legacy.transform.localScale = Vector3.one * .525f;
            legacy.transform.localPosition = new Vector3(.1f, .05f, .6f);
            demo.controlPanel = legacy;
            var panel = QuestTaskNavigation.Create(dock);
            var transport = root.AddComponent<SharedSceneClient>();
            var station = new QuestStack9Panel(panel, transport, null, demo.Connect);
            var title = station.Title;
            typeof(QuestSharedSpaceDemo).GetField("taskPanel", PrivateInstance).SetValue(demo, panel);
            typeof(QuestSharedSpaceDemo).GetField("station", PrivateInstance).SetValue(demo, station);
            demo.pointer = root.AddComponent<LineRenderer>();
            demo.pointer.positionCount = 2;
            void Call(string name, params object[] args) =>
                typeof(QuestSharedSpaceDemo).GetMethod(name, PrivateInstance).Invoke(demo, args);
            void Aim(Ray ray, bool tracked, bool pressed, bool held) =>
                Call("RouteTaskPointer", ray, tracked, pressed, held);
            Ray RayAt(Vector3 local)
            {
                Vector3 direction = panel.transform.forward;
                return new Ray(panel.transform.TransformPoint(local) - .6f * direction, direction);
            }
            Call("FollowTaskPanel");
            var full = panel.transform.Find("Stack9 operator");
            var summary = panel.transform.Find("Stack9 summary");
            Require(full.gameObject.activeInHierarchy && title.text.Contains("OFFLINE") &&
                full.Find("Connect").gameObject.activeInHierarchy && panel.transform.Find("Shared scene") == null,
                "Only Stack9 should appear on startup without the station.");
            Require(Mathf.Approximately(panel.transform.lossyScale.x * ColorSortPanel.Width, .336f) &&
                Mathf.Approximately(legacy.transform.lossyScale.x, .525f), "Only task panel should be smaller.");

            Ray titleRay = RayAt(new Vector3(0, .265f, -.014f));
            Vector3 start = panel.transform.position;
            Aim(titleRay, true, false, false);
            Require(title.color == Color.cyan && demo.pointer.enabled, "Title hover should be visible.");
            Aim(titleRay, true, true, true);
            Require(panel.transform.parent == root.transform && Vector3.Distance(start, panel.transform.position) < .0001f,
                "Title capture must preserve the grabbed pose.");
            Vector3 delta = new Vector3(.15f, -.06f, .20f);
            Aim(new Ray(titleRay.origin + delta, titleRay.direction), true, false, true);
            Require(Vector3.Distance(start + delta, panel.transform.position) < .0001f, "Drag must translate laterally and in depth.");
            Aim(titleRay, true, false, false);
            dock.position += Vector3.right;
            Call("FollowTaskPanel");
            Require(Vector3.Distance(start + delta, panel.transform.position) < .0001f, "Released panel should stay in local world.");
            Aim(RayAt(new Vector3(0, .265f, -.014f)), true, true, true);
            Aim(titleRay, false, false, true);
            Aim(titleRay, true, false, true);
            Require(Vector3.Distance(start + delta, panel.transform.position) < .0001f,
                "Tracking recovery with a held trigger must not resume the drag or click another button.");

            var collapseRay = RayAt(new Vector3(.282f, .265f, -.018f));
            Aim(collapseRay, true, false, false);
            Aim(collapseRay, true, true, true);
            Require(summary.gameObject.activeInHierarchy && !full.gameObject.activeInHierarchy &&
                !title.gameObject.activeInHierarchy && panel.transform.parent == root.transform,
                "Click Compact folds the full controls in place without starting a drag.");
            Require(summary.Find("Summary 0").GetComponent<TextMesh>().text.Contains("OFFLINE"),
                "Compact status should report connection state without a task connection.");
            var expandRay = RayAt(new Vector3(.195f, .085f, -.018f));
            Aim(expandRay, true, false, false);
            Aim(expandRay, true, true, true);
            Require(!summary.gameObject.activeSelf && full.gameObject.activeInHierarchy,
                "Expand should restore the full panel at its pinned position.");
            Call("OnPanelButton");
            Call("FollowTaskPanel");
            Require(summary.gameObject.activeSelf && panel.transform.parent == dock &&
                Vector3.Distance(panel.transform.position, legacy.transform.position) < .0001f,
                "A should fold and recall the panel to the right hand.");
            Call("OnPanelButton");
            Require(full.gameObject.activeInHierarchy && !summary.gameObject.activeSelf,
                "A must restore Stack9.");
        }
        finally { UnityEngine.Object.DestroyImmediate(root); }
    }

    private static void CheckSavedScene()
    {
        const string path = "Assets/Scenes/SampleScene.unity";
        Scene scene = SceneManager.GetSceneByPath(path);
        bool opened = !scene.isLoaded;
        if (opened) scene = EditorSceneManager.OpenScene(path, OpenSceneMode.Additive);
        try
        {
            bool cameraActive = false;
            foreach (var root in scene.GetRootGameObjects())
            {
                foreach (var stream in root.GetComponentsInChildren<QuestCameraBinaryTcpStreamer>(true))
                    cameraActive |= stream.isActiveAndEnabled;
            }
            Require(cameraActive, "Install the optional RGB-D rig before running this camera integration check.");
        }
        finally { if (opened) EditorSceneManager.CloseScene(scene, true); }
    }

    private static void Require(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }
}
