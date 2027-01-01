using System;
using HoloSync;
using UnityEngine;

/// <summary>Presentation of the station's nominal prediction. No outbound messages.</summary>
public sealed class QuestTwinClip
{
    [Serializable] public sealed class Packet
    {
        public int id, action, stop;
        public string status, kind, data;
        public float[] local_from_ots, hit, demo_cube;
    }

    private const int Stride = 87, Capacity = 32;
    public const int Nodes = 14;
    private static readonly string[] Labels = { "Power", "Open", "Rise", "Approach", "Descend",
        "Grip", "Lift", "Carry", "Place", "Release", "Withdraw", "Home" };
    private readonly Vector3[] points = new Vector3[Capacity * Nodes];
    private readonly float[] times = new float[Capacity];
    private readonly bool[] closed = new bool[Capacity];
    private readonly int[] actions = new int[Capacity];
    private int count, id, first, last, leg;
    private Matrix4x4 local;
    private string world, phase;
    private double updated, began, duration;
    public string Label { get; private set; }
    public bool Risk { get; private set; }
    public bool ObstacleOnly { get; private set; }
    public Vector3 Hit { get; private set; }
    public bool HasDemoCube { get; private set; }
    private Vector3 demoCenter;
    public Vector3 Corner(int i) => Local(demoCenter + new Vector3((i&1)==0 ? -1 : 1,
        (i&2)==0 ? -1 : 1,(i&4)==0 ? -1 : 1)*.01475f);
    public bool Visible(string current, double now) => count > 0 && !string.IsNullOrEmpty(current) &&
        world == current && now >= updated && now - updated <= .8;

    public void Clear()
    {
        count = id = 0;
        Label = world = phase = null;
        Risk = ObstacleOnly = HasDemoCube = false;
    }

    private static float Mm(byte[] raw, int o) => (short)(raw[o] | raw[o + 1] << 8) * .001f;

    private bool Decode(string payload)
    {
        if (string.IsNullOrEmpty(payload) || payload.Length > 3712) return false;
        byte[] raw;
        try { raw = Convert.FromBase64String(payload); }
        catch (FormatException) { return false; }
        if (raw.Length % Stride != 0 || raw.Length < 2 * Stride || raw.Length > Capacity * Stride) return false;
        count = raw.Length / Stride;
        for (int f = 0; f < count; f++)
        {
            int o = f * Stride;
            int a = actions[f] = raw[o];
            if (a >= Labels.Length || raw[o+1] > 1 || (f > 0 && a < actions[f-1])) return false;
            closed[f] = raw[o+1] == 1;
            times[f] = a + raw[o+2] / 255f;
            if (f > 0 && times[f] < times[f-1]) return false;
            for (int j = 0; j < Nodes; j++)
            {
                int k = o + 3 + 6*j;
                points[f*Nodes+j] = new Vector3(Mm(raw,k), Mm(raw,k+2), Mm(raw,k+4));
            }
        }
        return true;
    }

    public void Accept(QuestStack9State.Operator op, double now)
    {
        var packet = op.twin;
        if (!op.paired || packet == null || packet.id <= 0 || op.ots != "LIVE" ||
            string.IsNullOrWhiteSpace(op.local_world_id) ||
            (op.phase != "RUNNING" && op.phase != "CHECK" && op.phase != "TAKEOVER") ||
            packet.local_from_ots == null || packet.local_from_ots.Length != 12 ||
            packet.action < -1 || packet.action >= Labels.Length)
        { Clear(); return; }
        bool fresh = packet.id != id || world != op.local_world_id || phase != op.phase;
        if (fresh && !Decode(packet.data)) { Clear(); return; }
        local = Matrix4x4.identity;
        for (int i = 0; i < 12; i++)
        {
            float v = packet.local_from_ots[i];
            if (float.IsNaN(v) || Mathf.Abs(v) > 100f) { Clear(); return; }
            local[i/4,i%4] = v;
        }
        if (Mathf.Abs(local.determinant-1f) > .01f) { Clear(); return; }
        Risk = packet.status == "predicted_overlap" || packet.status == "review_margin";
        ObstacleOnly = packet.kind == "obstacle_center";
        HasDemoCube = packet.demo_cube != null && packet.demo_cube.Length != 0;
        if (HasDemoCube)
        {
            if (!Risk || op.phase!="CHECK" || op.mode!="CHECK" || packet.demo_cube.Length != 3)
            { Clear(); return; }
            demoCenter = new Vector3(packet.demo_cube[0], packet.demo_cube[1], packet.demo_cube[2]);
            if (!(demoCenter.sqrMagnitude < 4096)) { Clear(); return; }
        }
        if (Risk)
        {
            if (op.phase == "RUNNING" || packet.hit == null || packet.hit.Length != 3 ||
                (packet.kind != "contact_estimate" && !ObstacleOnly) ||
                packet.stop < 0 || packet.stop >= count)
            { Clear(); return; }
            var p = new Vector3(packet.hit[0], packet.hit[1], packet.hit[2]);
            if (!(p.sqrMagnitude < 4096)) { Clear(); return; }
            Hit = Local(p);
        }
        else if (packet.status != "no_predicted_intersection" || op.phase == "TAKEOVER")
        { Clear(); return; }
        int next = packet.action < 0 ? -1 : Mathf.Clamp(packet.action+1,3,11);
        if (fresh || next != leg)
        {
            id = packet.id;
            world = op.local_world_id;
            phase = op.phase;
            leg = next;
            began = now;
            first = 0;
            last = Risk ? packet.stop : count-1;
            if (next >= 0)
            {
                int start = 0;
                while (start < count && actions[start] < next) ++start;
                if (start == count || actions[start] != next) { Clear(); return; }
                first = Mathf.Max(0,start-1);
                last = start;
                while (last+1 < count && actions[last+1] == next) ++last;
            }
            duration = next < 0 ? (Risk ? 3.0 : 8.0) : next == 5 || next == 9 ? .55 : 1.55;
            Label = Risk ? (ObstacleOnly ? "BLOCKER CENTER" :
                packet.status == "review_margin" ? "LOW CLEARANCE" : "PREDICTED CONTACT") +
                "  /  " + Labels[actions[last]] :
                next < 0 ? "SIM  /  Full transfer" : "SIM  /  " +
                (packet.action == 11 ? "Return" : "Next  " + Labels[next]);
            if (HasDemoCube) Label = "SIMULATED OBSTACLE  /  " + Labels[actions[last]];
        }
        updated = now;
    }

    private Vector3 Local(Vector3 p) => SpatialConversion.ProtocolPosition(local.MultiplyPoint3x4(p));

    public float Sample(double now, Vector3[] dst)
    {
        if (count == 0 || dst.Length != Nodes) return 0f;
        float t = Mathf.SmoothStep(0, 1, Mathf.Clamp01((float)((now - began)/duration)));
        float clock = Mathf.Lerp(times[first], times[last], t);
        int right = first;
        while (right < last && times[right] <= clock) ++right;
        int left = Mathf.Max(first,right-1);
        float w = times[right] == times[left] ? 1 : Mathf.InverseLerp(times[left],times[right],clock);
        for (int i=0; i<Nodes; ++i)
            dst[i] = Local(Vector3.Lerp(points[left*Nodes+i], points[right*Nodes+i], w));
        return Mathf.Lerp(closed[left] ? 1f : 0f, closed[right] ? 1f : 0f, w);
    }
}
