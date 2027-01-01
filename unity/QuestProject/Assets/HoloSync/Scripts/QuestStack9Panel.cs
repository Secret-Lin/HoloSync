using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using HoloSync;
using UnityEngine;

/// <summary>Station-controlled operator page, mounted on the existing draggable task panel.</summary>
public sealed class QuestStack9Panel
{
    private static readonly Color Ink = new Color(.91f, .96f, 1);
    private static readonly Color Accent = new Color(.42f, .83f, .96f);
    private static readonly Color Alert = new Color(1, .78f, .40f);
    private static readonly Color Success = new Color(.41f, .92f, .74f);
    private static readonly Color Surface = new Color(.063f, .106f, .153f);
    private static readonly string[] Commands = { "DONE", "RESUME", "RESUME ONE", "ALL", "CANCEL" };
    private readonly QuestTaskNavigation nav;
    private readonly SharedSceneClient transport;
    private readonly QuestCameraBinaryTcpStreamer stream;
    private readonly QuestStack9State state = new QuestStack9State();
    private readonly Dictionary<string, Transform> buttons = new Dictionary<string, Transform>();
    private readonly List<string> lines = new List<string>();
    private readonly TextMesh[] body = new TextMesh[10], brief = new TextMesh[5];
    private readonly TextMesh[] piles = new TextMesh[4];
    private readonly GameObject full, small;
    private readonly Action reconnect;
    private bool compact, released, titleFocused;
    private Color titleTint;
    private string hover;
    // Last terminal display only. Never retain the prompt, ticket, locations,
    // operator role or action permissions across a disconnect.
    private string lastOutcome, lastDetail;
    private int[] lastLayers;
    private int pages;
    private double nextRender;
    public const int MarkerCapacity = 12;
    public bool Preview => state.Prompt?.mode == "PREVIEW" && state.Prompt.phase == "SENSORS";
    public TextMesh Title => body[0];
    public QuestTwinClip ActiveTwin(string world)
    {
        return transport.IsReady && state.Live(Now) && state.Twin.Visible(world, Now) ? state.Twin : null;
    }
    private static double Now => Time.realtimeSinceStartupAsDouble;

    public QuestStack9Panel(QuestTaskNavigation navigation, SharedSceneClient client, QuestCameraBinaryTcpStreamer camera,
        Action connect = null)
    {
        reconnect = connect;
        nav = navigation;
        transport = client;
        stream = camera;
        full = Card("Stack9 operator", .806f, .606f);
        small = Card("Stack9 summary", .58f, .238f);
        for (int i = 0; i < brief.Length; ++i)
            brief[i] = Label(small, "Summary " + i, -.27f, .085f - .042f * i);
        AddButton(small, "Expand", .195f, .085f, .15f);
        float[] y = { .265f, .223f, .142f, .106f, .073f, .040f, .003f, -.034f, -.070f, -.266f };
        for (int i = 0; i < body.Length; ++i) body[i] = Label(full, "Status " + i, -.363f, y[i]);
        AddButton(full, "Compact", .282f, .265f, .17f);
        for (int i = 0; i < piles.Length; ++i)
        {
            float x = -.281f + .1875f * i;
            nav.Quad(full.transform, "Stack " + (i + 1), new Vector3(x, .182f, -.006f), .178f,
                .038f, new Color(.10f, .19f, .25f));
            piles[i] = Label(full, "Layers " + (i + 1), x, .182f, TextAnchor.MiddleCenter);
        }
        for (int i = 0; i < Commands.Length; ++i)
            AddButton(full, Commands[i], (i % 3 - 1) * .253f, -.133f - .071f * (i / 3), .231f);
        AddButton(full, "More", .253f, -.204f, .231f);
        AddButton(full, "Back", -.178f, -.164f, .26f);
        AddButton(full, "Confirm", .178f, -.164f, .26f);
        AddButton(full, "Connect", 0, -.133f, .231f);
        // The station card owns the entire lifetime, including connection and pairing.
        SetCompact(false);
    }

    private GameObject Card(string name, float width, float height)
    {
        var card = new GameObject(name);
        card.transform.SetParent(nav.transform, false);
        nav.Quad(card.transform, "Outline", Vector3.zero, width, height, Accent);
        nav.Quad(card.transform, "Surface", new Vector3(0, 0, -.002f), width - .006f, height - .006f, Surface);
        card.SetActive(false);
        return card;
    }

    private static TextMesh Label(GameObject parent, string name, float x, float y,
        TextAnchor anchor = TextAnchor.MiddleLeft) =>
        QuestTaskNavigation.Text(parent.transform, name, new Vector3(x, y, -.012f), "--", anchor, .73f, .017f);

    private void AddButton(GameObject parent, string action, float x, float y, float width) =>
        buttons[action] = nav.Button(parent.transform, action, x, y, width);

    public void SetCompact(bool value)
    {
        compact = value;
        full.SetActive(!compact);
        small.SetActive(compact);
        CancelInput();
        Render();
    }

    public void Receive(string raw, ColorSortSnapshot accepted)
    {
        if (accepted == null) return;
        if (accepted.task_mode != "stack9")
        {
            // A legacy service cannot open a different page or leave an old action armed.
            if (state.Prompt != null) Disconnect();
            return;
        }
        var before = state.Prompt;
        long revision = state.Report?.revision ?? -1;
        if (!state.Receive(raw, Now)) return;
        string phase = state.Prompt.phase;
        bool terminal = phase == "COMPLETE" || phase == "STOPPED" || phase == "CANCELLED";
        lastOutcome = terminal ? phase : null;
        lastDetail = terminal ? Clean(state.Prompt.detail) : null;
        lastLayers = terminal ? Counts(state.Report.stack9?.site_prefix_layers) : null;
        // Heartbeats and newly projected positions update the state immediately.
        // Redraw unchanged instructions at most every 200 ms, independent of the pose rate.
        if (before?.prompt_id != state.Prompt.prompt_id || before?.paired != state.Prompt.paired ||
            before?.phase != state.Prompt.phase || (!Preview && revision != state.Report.revision))
        {
            released = false;
            nextRender = 0;
        }
    }

    public void Disconnect()
    {
        // Keep the offline page visible instead of falling back to unrelated cube controls.
        state.Reset();
        CancelInput();
        Render();
    }

    public void CancelInput()
    {
        Hover(null);
        released = false;
        if (state.Selection != null) { state.ClearChoice(); nextRender = 0; }
    }

    public void Refresh()
    {
        string previous = state.Selection;
        state.Expire(Now);
        if (previous != state.Selection || Now >= nextRender) Render();
    }

    public QuestStack9State.Target[] Targets(out string world)
    {
        world = state.Prompt?.local_world_id;
        return transport.IsReady && state.MarkersLive(Now) ? state.Prompt.targets : null;
    }

    public QuestStack9State.Target Target(int index, out string world)
    {
        var targets = Targets(out world);
        return targets != null && index >= 0 && index < MarkerCapacity && index < targets.Length ? targets[index] : null;
    }

    private static string Clean(string text) => (text ?? "").Replace('\r', ' ').Replace('\n', ' ').Trim();

    private void Split(string text)
    {
        string rest = Clean(text);
        while (rest.Length > 0 && lines.Count < 96)
        {
            int length = Math.Min(48, rest.Length);
            if (length < rest.Length)
            {
                int word = rest.LastIndexOf(' ', length);
                if (word > 0) length = word;
            }
            lines.Add(rest.Substring(0, length));
            rest = rest.Substring(length).TrimStart();
        }
    }

    private static string Pile(int count) => count == 0 ? "- - -" : count == 1 ? "R - -" :
        count == 2 ? "R G -" : count == 3 ? "R G B" : "?";

    private static int[] Counts(QuestStack9State.Layers levels) => levels == null ?
        new[] { -1, -1, -1, -1 } : new[] { levels.S1, levels.S2, levels.S3, levels.S4 };

    private static void Write(TextMesh line, string value, Color tint, float width = .73f, float height = .017f)
    {
        value = Clean(value);
        if (line.text != value) ColorSortPanel.Fit(line, value, width, height);
        if (line.color != tint) line.color = tint;
    }

    public void FocusTitle(bool focused)
    {
        if (titleFocused == focused) return;
        titleFocused = focused;
        Title.color = titleFocused ? Color.cyan : titleTint;
    }

    private static string Meaning(string action)
    {
        switch (action)
        {
            case "RESUME": return "Robot may move. Continue remaining steps.";
            case "RESUME ONE": return "Robot may move. Execute ONE step only.";
            case "ALL": return "Open final review for S1 - S4. No acceptance yet.";
            case "DONE": return "I completed the requested check or action.";
            case "CANCEL": return "End the waiting task. This is not an emergency stop.";
            default: return "";
        }
    }

    private void Render()
    {
        double now = Now;
        nextRender = now + .2;
        var op = state.Prompt;
        bool live = transport.IsReady && state.Live(now);
        bool paired = live && op.paired;
        bool pairing = live && !paired && !string.IsNullOrEmpty(op.pair_code);
        bool connecting = !transport.IsReady &&
            (transport.Status == "Connecting" || transport.Status == "Waiting for scene");
        string phase = connecting ? "CONNECTING" : !transport.IsReady ? "OFFLINE" : !live ? "WAITING FOR PC" : op.phase;
        Color tint = !paired || phase == "TAKEOVER" || phase == "STOPPED" ? Alert :
            phase == "COMPLETE" ? Success : Accent;
        bool history = !live && lastOutcome != null;
        string role = paired ? "PAIRED" : !live ? "NO CONTROL" : pairing ? "PC CODE   " + op.pair_code : "VIEW ONLY";
        string title = live ? Clean(op.title) : history ? "Last result   /   " + lastOutcome :
            connecting ? "Opening the task connection..." :
            transport.IsReady ? "Connected. Waiting for the Stack9 service." : "Select Connect or click the right stick to reconnect.";
        string step = live ? Clean(op.step) : "";
        string camera = stream != null ? stream.TaskStreamStatus : "UNAVAILABLE";
        string sensor = live ? "QCAM " + camera + "   |   " + Clean(op.sensor) + "   |   OTS " + Clean(op.ots) : "";
        string annotation = paired ? Clean(op.notice) : "";
        if (annotation.Length == 0 && paired && state.Twin.Visible(op.local_world_id, now))
            annotation = state.Twin.Label + "   |   OTS " + Clean(op.ots);
        if (annotation.Length == 0 && paired && op.twin?.status == "unknown_ik")
            annotation = "Arm path unresolved   /   No predicted contact point";
        if (annotation.Length != 0) sensor = annotation;
        int[] counts = history ? lastLayers : Counts(state.Report?.stack9?.site_prefix_layers);
        if (compact)
        {
            Write(brief[0], phase, tint, .36f, .02f);
            Write(brief[1], role + (step.Length > 0 ? "   " + step : ""), Ink, .54f);
            Write(brief[2], title, tint, .54f);
            Write(brief[3], live || history ? $"Layers    S1   {counts[0]}     S2   {counts[1]}     S3   {counts[2]}     S4   {counts[3]}" :
                "Controls locked", Ink, .54f);
            Write(brief[4], live ? sensor : "A to expand", Ink, .54f);
            return;
        }

        titleTint = tint;
        Write(body[0], "Stack9   /   " + phase, titleFocused ? Color.cyan : tint, .51f, .023f);
        Write(body[1], role + "     " + step + "     " + (live ? Clean(op.mode) : ""), paired ? Ink : Alert);
        for (int i = 0; i < piles.Length; ++i)
            Write(piles[i], $"S{i + 1}    " + (live || history ? Pile(counts[i]) : "-"), live && counts[i] == 3 ? Success : Ink, .16f);
        Write(body[2], title, tint, .73f, .019f);
        lines.Clear();
        if (pairing) Split("Enter the headset code at the PC to pair.");
        if (!live && !history && !connecting)
            Split(transport.IsReady ? "Right stick to disconnect or reconnect." : Clean(transport.Status));
        if (history)
        {
            Split("Last report only. Right stick to reconnect.");
            Split(lastDetail);
        }
        if (live) Split(op.detail);
        if (live && !string.IsNullOrEmpty(op.feedback)) Split(op.feedback);
        pages = Math.Max(1, (lines.Count + 2) / 3);
        int page = state.Page % pages;
        for (int i = 0; i < 3; ++i)
        {
            int row = page * 3 + i;
            Write(body[i + 3], row < lines.Count ? lines[row] : "", Ink);
        }
        Write(body[6], sensor, annotation.Length > 0 ? Alert : Accent, .73f, .015f);

        bool confirming = state.Selection != null;
        foreach (var action in Commands)
            buttons[action].gameObject.SetActive(live && !confirming && state.CanSend(action, now));
        buttons["Connect"].gameObject.SetActive(!transport.IsReady && !connecting && reconnect != null);
        buttons["More"].gameObject.SetActive(!confirming && pages > 1);
        buttons["Confirm"].gameObject.SetActive(confirming);
        buttons["Back"].gameObject.SetActive(confirming);
        Write(body[7], confirming ? "Confirm    " + state.Selection : state.Feedback ??
            (pages > 1 ? $"Instructions {page + 1}/{pages}   |   More for next page" : ""),
            confirming ? Alert : Ink);
        bool finalReview = live && op.final_review;
        Write(body[8], confirming && finalReview && state.Selection == "DONE" ?
            "All four stacks are correct. Accept all 12 and finish." :
            confirming ? Meaning(state.Selection) : paired && op.phase == "READY" ?
            "RESUME continues the task. RESUME ONE runs a single step." :
            paired && finalReview ? "DONE accepts all four stacks and ends the task." :
            paired && state.CanSend("ALL", now) ? "DONE for this request. ALL opens final review." :
            paired && state.CanSend("DONE", now) ? "Verify the request and withdraw before DONE." :
            !live ? "Offline controls cannot stop motion." : "", Alert);
        Write(body[9], "Stay clear before confirming.   |   Left trigger to select   |   A to fold / recall", Ink, .73f, .013f);
    }

    private void Hover(string name)
    {
        if (hover == name) return;
        if (hover != null) nav.Paint(buttons[hover].GetComponent<Renderer>(), Accent);
        hover = name;
        if (hover != null) nav.Paint(buttons[hover].GetComponent<Renderer>(), Color.white);
    }

    public float Point(Ray ray, bool pressed, bool held, Action<bool> fold)
    {
        if (!held && !pressed) released = true;
        string hit = null;
        float length = 1.5f;
        foreach (var pair in buttons)
        {
            Transform t = pair.Value;
            if (!t.gameObject.activeInHierarchy || Vector3.Dot(ray.direction, t.forward) <= 0 ||
                !new Plane(t.forward, t.position).Raycast(ray, out float d) || d > 5) continue;
            Vector3 p = t.InverseTransformPoint(ray.GetPoint(d));
            if (Mathf.Abs(p.x) > .5f || Mathf.Abs(p.y) > .5f) continue;
            hit = pair.Key;
            length = d;
            break;
        }
        Hover(hit);
        bool click = pressed && released;
        if (pressed) released = false;
        if (!click || hit == null) return length;
        if (hit == "Connect" && !transport.IsReady) reconnect?.Invoke();
        else if (hit == "Compact" || hit == "Expand") fold(!compact);
        else if (hit == "More") state.NextPage(pages);
        else if (hit == "Back") state.ClearChoice();
        else if (hit == "Confirm")
        {
            var command = state.Confirm(Now);
            if (command != null) _ = Submit(command);
        }
        else state.Select(hit, Now);
        Render();
        return length;
    }

    private async Task Submit(SceneCommand command)
    {
        try
        {
            var ack = await transport.Command(command);
            state.Receipt(command, ack.type == "stack9_ack" ? ack.message ?? "Received by PC" :
                "Unexpected reply. Check PC before continuing.");
        }
        catch (Exception ex)
        {
            state.Receipt(command, "Check PC: " + ex.Message);
        }
        nextRender = 0;
    }
}
