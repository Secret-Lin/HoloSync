using System;
using HoloSync;
using UnityEngine;

public static class QuestStack9Check
{
    public static void RunTwinBatch()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Batch only");
        try { RunTwin(); UnityEditor.EditorApplication.Exit(0); }
        catch (Exception ex) { Debug.LogException(ex); UnityEditor.EditorApplication.Exit(1); }
    }

    // -executeMethod QuestStack9Check.RunTwinBatch -stackTwinPackets <packets.jsonl>
    // Uses actual Python-produced snapshots. No Wi-Fi, XR runtime or device.
    public static void RunTwin()
    {
        string[] args = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(args,"-stackTwinPackets");
        Check(i >= 0 && i+1 < args.Length,"offline reports required");
        var lines = System.IO.File.ReadAllLines(args[i+1]);
        Check(lines.Length == 3,"missing frames");
        var state = new QuestStack9State();
        Check(state.Receive(lines[0],1) && state.Twin.Visible("fixture",1),"live forecast");
        Check(!state.Twin.Risk && !state.Twin.HasDemoCube && state.Twin.Label.Contains("Descend"),
            "next action follows commanded phase");
        var nodes = new Vector3[14];
        state.Twin.Sample(1,nodes);
        Vector3 tcp = nodes[9];
        Check(state.Receive(lines[1],1.2) && state.Twin.Visible("fixture",1.2),"cache hit");
        state.Twin.Sample(1.8,nodes);
        Check(Vector3.Distance(nodes[9],tcp) > .003f && nodes[9].y < tcp.y,"interpolated descent");
        Check(!state.Twin.Visible("fixture",2.1) && !state.Twin.Visible("recenter",1.3),"expiry and world");
        Check(!state.CanSend("RESUME",1.3),"display cannot grant motion");
        Check(state.Receive(lines[2],3) && state.Twin.Visible("fixture",3) && state.Twin.Risk &&
            state.Twin.HasDemoCube && !state.Twin.ObstacleOnly, "demo prediction and marker");
        var hit = state.Prompt.twin.hit;
        Check((state.Twin.Hit-new Vector3(hit[0],hit[1],-hit[2])).magnitude < .00001f,"OTS to Unity");
        var root = new GameObject("Twin test");
        var rig = new QuestTwinMesh(root.transform);
        try
        {
            rig.Draw(state.Twin,3.1);
            rig.Draw(state.Twin,7);
            var mesh = root.GetComponentInChildren<MeshFilter>().sharedMesh;
            Check(mesh && mesh.vertexCount > 500 && mesh.bounds.Contains(state.Twin.Hit),"preview geometry");
            rig.Hide();
            Check(root.GetComponentInChildren<MeshFilter>() == null,"lost tracking hides mesh");
        }
        finally
        {
            rig.Dispose();
            UnityEngine.Object.DestroyImmediate(root);
        }
        state.Reset();
        Check(state.Receive(lines[1],8) && !state.Twin.Visible("fixture",8),"no keyframe on new connection");
        Debug.Log("PASS Quest Twin: next action, interpolation, cache, demo, hit, mesh, stale pose and reset.");
        Run();
    }

    private static void Check(bool pass, string error)
    {
        if (!pass) throw new InvalidOperationException("Stack9: " + error);
    }

    private static string Message(string id, long revision = 7, bool paired = true, string phase = "READY",
        string ticket = "initial-ticket") =>
        JsonUtility.ToJson(new QuestStack9State.Snapshot {
            protocol_version = 1, type = "color_sort_snapshot", task_mode = "stack9",
            color_sort_session_id = "station01", revision = revision,
            stack9 = new QuestStack9State.Stack {
                status = "HUMAN_TAKEOVER", site_prefix_layers = new QuestStack9State.Layers { S1 = 1, S2 = 2, S3 = 3 }
            },
            stack9_operator = new QuestStack9State.Operator {
                phase = phase, prompt_id = id, paired = paired, ticket = ticket, title = "Check S2", detail = "Review the green cube.",
                step = "GREEN / S2", mode = "TEST", local_world_id = "world-A", markers_valid = true,
                targets = new[] { new QuestStack9State.Target {
                    site = "S2", layer = 2, color = "green", position = new float[] { 1, 2, 3 }
                }},
                allowed = new[] { "RESUME", "RESUME ONE", "DONE", "ALL", "CANCEL", "START" }
            }
        });

    public static void Run()
    {
        // Before the first image the PC board has no observed timestamp.
        // The legacy listener runs before the operator panel on the same socket.
        var initial = JsonUtility.FromJson<ColorSortSnapshot>(
            @"{""protocol_version"":1,""type"":""color_sort_snapshot"",""frame_id"":""ots_world"",
            ""color_sort_session_id"":""station01"",""revision"":0,""task_mode"":""stack9"",
            ""observed_at_s"":null,""scene_age_s"":null,""scene_fresh"":false,
            ""fusion_audit"":{""scene_max_age_s"":null},""goal"":{""red"":4,""green"":4,""blue"":4},
            ""progress"":{""red"":0,""green"":0,""blue"":0},""tracks"":[],""operations"":[]}");
        Check(new ColorSortState().Accept(initial, 0), "pre-camera pairing snapshot");
        var state = new QuestStack9State();
        Check(state.Receive(Message("a", paired: false), 0), "packet");
        Check(!state.CanSend("RESUME", 0), "unpaired");
        state.Receive(Message("a"), .1);
        Check(!state.CanSend("START", .1), "initial START must stay on PC");
        Check(state.MarkersLive(.3) && !state.MarkersLive(1.2), "marker timeout");
        state.Select("RESUME", .2);
        state.Receive(Message("b"), .3);
        Check(state.Confirm(.4) == null, "changed prompt");
        state.Select("RESUME ONE", .4);
        state.Receive(Message("b", 8), .5);
        Check(!state.Receive(Message("b"), .6) && state.Confirm(.7) == null, "old revision");
        state.Select("RESUME ONE", .8);
        state.Receive(Message("b", 8, ticket: "rotated"), .85);
        var request = state.Confirm(.9);
        Check(request != null && request.type == "stack9_command" && request.operation_id == "b" && request.object_id == "rotated" &&
            request.expected_revision == 8 && request.color_sort_session_id == "station01" &&
            request.decision == "RESUME ONE", "command scope");
        var wire = JsonUtility.FromJson<SceneCommand>(JsonUtility.ToJson(request));
        Check(wire.protocol_version == 1 && wire.object_id == "rotated" && wire.expected_revision == 8 &&
            wire.operation_id == "b" && wire.decision == "RESUME ONE", "serialized command scope");
        Check(state.Confirm(1) == null, "duplicate confirm");
        state.Receipt(request, "ACK");
        state.Receive(Message("b", 8), 1.1);
        Check(!state.CanSend("RESUME", 1.2), "consumed prompt replay");
        state.Receive(Message("c", 9, phase: "RUNNING"), 1.3);
        Check(!state.CanSend("DONE", 1.4), "actions during motion");
        state.Receive(Message("no-ticket", 9, ticket: ""), 1.5);
        Check(!state.CanSend("RESUME", 1.6), "missing action ticket");
        state.Receive(Message("d", 10, phase: "TAKEOVER"), 2);
        state.Select("ALL", 2.1);
        Check(state.Confirm(4.2) == null, "stale heartbeat");
        state.Receive(Message("e", 11), 5);
        state.Select("RESUME", 5.1);
        for (int i = 6; i < 17; ++i) state.Receive(Message("e", 11), i);
        Check(state.Confirm(16) == null, "choice expired despite fresh heartbeat");
        state.Select("DONE", 16.1);
        state.Reset();
        Check(state.Confirm(16.2) == null && !state.MarkersLive(16.2), "disconnected");
        CheckPanel();
        Debug.Log("PASS: Quest Stack9 pair, prompt, confirmation, stale reports, motion lockout, task overlay and arrows.");
    }

    private static void CheckPanel()
    {
        var root = new GameObject("Stack9 test");
        try
        {
            var transport = root.AddComponent<SharedSceneClient>();
            void Set(object obj, string key, object value) =>
                obj.GetType().GetProperty(key).GetSetMethod(true).Invoke(obj, new[] { value });
            Set(transport, "IsReady", true);
            var nav = QuestTaskNavigation.Create(root.transform);
            var panel = new QuestStack9Panel(nav, transport, null);
            var message = Message("selected");
            panel.Receive(message, JsonUtility.FromJson<ColorSortSnapshot>(message));
            panel.SetCompact(false);
            var card = nav.transform.Find("Stack9 operator");
            bool Visible(string name) => card.Find(name).gameObject.activeInHierarchy;
            Check(Visible("RESUME ONE") && !Visible("Confirm"), "action layout");
            var button = card.Find("RESUME ONE");
            var ray = new Ray(button.position - .5f * button.forward, button.forward);
            panel.Point(ray, false, false, panel.SetCompact);
            panel.Point(ray, true, true, panel.SetCompact);
            Check(Visible("Confirm") && !Visible("RESUME ONE"), "distinct confirm target");
            panel.CancelInput();
            panel.Refresh();
            Check(!Visible("Confirm"), "tracking interruption");
            var marker = QuestTrackMarker.Create(root.transform);
            var telemetry = root.AddComponent<PoseTelemetryReporter>();
            telemetry.trackingFrame = root.transform;
            Set(telemetry, "WorldId", "world-A");
            var target = panel.Target(0, out var world);
            marker.RefreshStackTarget(target, world, true, telemetry);
            Check(marker.gameObject.activeSelf && marker.transform.position == new Vector3(1, 2, -3), "marker mapping");
            marker.RefreshStackTarget(target, "world-B", true, telemetry);
            Check(!marker.gameObject.activeSelf, "marker world mismatch");
            var sensor = JsonUtility.FromJson<QuestStack9State.Snapshot>(Message("preview", 8, phase: "SENSORS"));
            sensor.stack9_operator.mode = "PREVIEW";
            sensor.stack9_operator.targets = new QuestStack9State.Target[12];
            for (int i = 0; i < 12; i++)
                sensor.stack9_operator.targets[i] = new QuestStack9State.Target {
                    site = "cube-" + i, color = "red", position = new[] { .1f * i, 1f, 2f }
                };
            message = JsonUtility.ToJson(sensor);
            panel.Receive(message, JsonUtility.FromJson<ColorSortSnapshot>(message));
            panel.Refresh();
            Check(panel.Preview && panel.Target(11, out _)?.site == "cube-11" && panel.Target(12, out _) == null,
                "twelve preview slots");
            var preview = QuestTrackMarker.CreatePreview(root.transform);
            preview.RefreshStackTarget(panel.Target(11, out world), world, true, telemetry);
            Check(preview.gameObject.activeSelf && preview.transform.position == new Vector3(1.1f, 1, -2) &&
                preview.GetComponentsInChildren<Renderer>().Length == 1, "single mesh preview");
            preview.RefreshStackTarget(panel.Target(11, out _), world, false, telemetry);
            Check(!preview.gameObject.activeSelf, "preview loss of tracking");
            panel.Receive("{}", new ColorSortSnapshot { task_mode = "other" });
            Check(card.gameObject.activeInHierarchy && !Visible("RESUME") && panel.Target(0, out _) == null,
                "non-stack session leaves only the waiting page");
            message = Message("end", 8, phase: "COMPLETE");
            panel.Receive(message, JsonUtility.FromJson<ColorSortSnapshot>(message));
            panel.Disconnect();
            Check(!Visible("RESUME") && !Visible("Confirm"), "offline controls");
            Check(card.Find("Status 2").GetComponent<TextMesh>().text.Contains("COMPLETE") &&
                panel.Target(0, out _) == null, "terminal history without spatial controls");
        }
        finally { UnityEngine.Object.DestroyImmediate(root); }
    }
}
