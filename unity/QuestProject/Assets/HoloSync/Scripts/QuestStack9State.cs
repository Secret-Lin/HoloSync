using System;
using System.Collections.Generic;
using HoloSync;
using UnityEngine;

/// <summary>One operator and one task prompt per connection. No robot commands or local task transitions.</summary>
public sealed class QuestStack9State
{
    [Serializable] public sealed class Target
    {
        public string site, color;
        public int layer;
        public float[] position;
    }

    [Serializable] public sealed class Operator
    {
        public QuestTwinClip.Packet twin;
        public string notice;
        public string phase, title, detail, step, prompt_id, pair_code, sensor, ots, feedback, mode, local_world_id, ticket;
        public string[] allowed;
        public bool paired, markers_valid, final_review;
        public Target[] targets;
    }

    [Serializable] public sealed class Layers { public int S1, S2, S3, S4; }
    [Serializable] public sealed class Stack { public string status; public Layers site_prefix_layers; }
    [Serializable] public sealed class Snapshot
    {
        public int protocol_version;
        public string type, task_mode, color_sort_session_id;
        public long revision;
        public Operator stack9_operator;
        public Stack stack9;
    }

    public Snapshot Report { get; private set; }
    public readonly QuestTwinClip Twin = new QuestTwinClip();
    public Operator Prompt => Report?.stack9_operator;
    public string Selection { get; private set; }
    public bool Busy => pending != null;
    public string Feedback { get; private set; }
    public int Page { get; private set; }
    private double received, deadline;
    private SceneCommand pending;
    private readonly HashSet<string> consumed = new HashSet<string>();

    // A fresh operator heartbeat can coexist with an old camera scene while the robot works.
    public bool Live(double now) => Report != null && now >= received && now - received <= 2;
    public bool MarkersLive(double now) => Live(now) && now - received <= 1 && Prompt.markers_valid &&
        !string.IsNullOrWhiteSpace(Prompt.local_world_id) && Prompt.targets != null;

    public void Reset()
    {
        Twin.Clear();
        Report = null;
        Selection = Feedback = null;
        pending = null;
        Page = 0;
        consumed.Clear();
    }

    public bool Receive(string raw, double now)
    {
        var next = JsonUtility.FromJson<Snapshot>(raw);
        if (next == null || next.type != "color_sort_snapshot" || next.protocol_version != 1 ||
            next.task_mode != "stack9" || string.IsNullOrWhiteSpace(next.color_sort_session_id) ||
            next.revision < 0 || string.IsNullOrEmpty(next.stack9_operator?.phase)) return false;
        if (Report != null && next.color_sort_session_id != Report.color_sort_session_id) Reset();
        if (Report != null && next.revision < Report.revision) return false;

        var op = next.stack9_operator;
        if (!Live(now) || next.revision != Report.revision || Prompt.prompt_id != op.prompt_id ||
            Prompt.phase != op.phase || Prompt.paired != op.paired || Prompt.step != op.step ||
            Prompt.final_review != op.final_review ||
            Prompt.title != op.title || Prompt.detail != op.detail)
        {
            Selection = Feedback = null;
            Page = 0;
        }
        Report = next;
        Twin.Accept(op, now);
        received = now;
        Expire(now);
        return true;
    }

    public bool CanSend(string action, double now)
    {
        if (!Live(now) || Busy || !Prompt.paired || string.IsNullOrWhiteSpace(Prompt.prompt_id) ||
            string.IsNullOrWhiteSpace(Prompt.ticket) ||
            consumed.Contains(Prompt.prompt_id) || Prompt.allowed == null ||
            Array.IndexOf(Prompt.allowed, action) < 0) return false;
        // The station must explicitly offer each action at a human decision boundary.
        if (Prompt.phase != "TAKEOVER" && Prompt.phase != "READY") return false;
        return action == "DONE" || action == "ALL" || action == "RESUME" ||
               action == "RESUME ONE" || action == "CANCEL";
    }

    public void Expire(double now)
    {
        if (Selection != null && (now > deadline || !CanSend(Selection, now))) ClearChoice();
    }

    public void ClearChoice() => Selection = null;
    public void NextPage(int count) => Page = count > 0 ? (Page + 1) % count : 0;

    public void Select(string action, double now)
    {
        if (!CanSend(action, now)) return;
        Selection = action;
        deadline = now + 10;
    }

    public SceneCommand Confirm(double now)
    {
        Expire(now);
        if (Selection == null) return null;
        pending = new SceneCommand {
            type = "stack9_command", operation_id = Prompt.prompt_id,
            // An issue-time proof for this station action only. The station uses
            // its own monotonic clock. Bind at the second click, not the first.
            object_id = Prompt.ticket,
            color_sort_session_id = Report.color_sort_session_id,
            expected_revision = Report.revision, decision = Selection
        };
        Selection = null;
        consumed.Add(pending.operation_id);
        Feedback = "Sent " + pending.decision + " | Waiting for PC";
        return pending;
    }

    public void Receipt(SceneCommand request, string message)
    {
        // A late ACK cannot affect a reconnected socket or a different prompt.
        if (pending == null || pending != request) return;
        pending = null;
        if (Prompt?.prompt_id == request.operation_id) Feedback = message;
    }
}
