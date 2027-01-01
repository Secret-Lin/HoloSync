using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

/// <summary>Study packets deliberately contain no answers, commands, or object identities.</summary>
public static class QuestImmersionProtocol
{
    public const int ProtocolVersion = 3;
    [Serializable] public sealed class Config
    {
        public string uri, slot, code, calibration_id;
        public float[] world_from_stimulus;

        public bool Calibrated => world_from_stimulus != null && world_from_stimulus.Length != 0;
        public void Check()
        {
            if (!Uri.TryCreate(uri, UriKind.Absolute, out Uri target) ||
                (target.Scheme != "ws" && target.Scheme != "wss") ||
                !string.IsNullOrEmpty(target.UserInfo) || target.Port == 8765 ||
                string.IsNullOrWhiteSpace(slot) || string.IsNullOrWhiteSpace(code))
                throw new ArgumentException("Check study endpoint and participant code");
            if (!Calibrated)
            {
                if (!string.IsNullOrWhiteSpace(calibration_id) && calibration_id != "rehearsal")
                    throw new ArgumentException("Calibration requires a transform");
                calibration_id = "rehearsal";
                return;
            }
            if (string.IsNullOrWhiteSpace(calibration_id) || calibration_id == "rehearsal")
                throw new ArgumentException("Calibration ID required");
            WorldMatrix(world_from_stimulus);
        }
    }

    [Serializable] public sealed class Request
    {
        public string type, slot, code, build, calibration_id, pending_token, reference_id;
        public int version = ProtocolVersion;
    }

    [Serializable] public sealed class Began
    {
        public string type = "began", token;
    }

    [Serializable] public sealed class Presented
    {
        public string type = "presented", token;
        public long first_present_ns;
    }

    [Serializable] public sealed class Packet
    {
        public string type, token, message;
        public bool practice, panel, animated;
        public int version, period, index, total, fixation_ms, display_ms, deadline_ms;
        public float radius, fovy;
        public float[] points, left, right, eye, look_at;

        public Vector3 Node(int i, int j) => Point(points, 3 * (14*i+j));
        public void Check()
        {
            if (type != "trial" || version != ProtocolVersion || string.IsNullOrWhiteSpace(token) || token.Length > 256 ||
                index < 1 || index > total || period < 0 || period > 4 ||
                fixation_ms < 100 || fixation_ms > 10000 || display_ms < 300 ||
                display_ms > 30000 || deadline_ms < 100 || deadline_ms > 60000 ||
                !(radius > .001f && radius < .1f) || !(fovy > 15 && fovy < 110))
                throw new ArgumentException("Invalid stimulus settings");
            CheckArray(points, 17 * 14 * 3);
            CheckArray(left, 3); CheckArray(right, 3); CheckArray(eye, 3); CheckArray(look_at, 3);
            Matrix4x4 reference = EyeFromBase(Point(eye), Point(look_at));
            Vector3 a=reference.MultiplyPoint3x4(Point(left)), b=reference.MultiplyPoint3x4(Point(right));
            if (a.z < .1f || b.z < .1f || a.x/a.z >= b.x/b.z)
                throw new ArgumentException("Ambiguous left/right regions");
        }
    }

    [Serializable] public sealed class HeadSample
    {
        public long ns;
        public int pose;
        public bool tracked;
        public float[] position, rotation, left, right, left_rotation, right_rotation;
    }

    [Serializable] public sealed class Result
    {
        public string type = "result", token, answer = "T", invalid_reason = "", interruption = "";
        public int confidence, device_drop, displayed_frames, pose_count;
        public int early_count, conflict_count;
        public long first_present_ns, response_ns, display_end_ns, prompt_ns;
        public List<int> pose_indices = new List<int>(17);
        public List<long> pose_first_ns = new List<long>(17);
        public List<long> pose_last_ns = new List<long>(17);
        public List<int> pose_frames = new List<int>(17);
        public List<HeadSample> head_samples = new List<HeadSample>(40);
        public float headset_pose_age_ms = -1, frame_gap_ms;
        public string timing_source = "unity_before_render_proxy";
        public float[] eye_position, eye_rotation, world_from_stimulus;
        public bool tracking_valid = true;
    }

    [Serializable] public sealed class Envelope
    {
        public int version;
        public string uri, slot, calibration_id, reference_id, build;
        public Result result;

        public void Save(string path)
        {
            // Retain the first choice until replacement with the confirmed
            // rating succeeds. Never delete a pending file on transport loss.
            string temporary=path+".tmp";
            using (var file=new FileStream(temporary,FileMode.Create,FileAccess.Write,FileShare.None))
            {
                byte[] data=System.Text.Encoding.UTF8.GetBytes(JsonUtility.ToJson(this));
                file.Write(data,0,data.Length);
                file.Flush(true);
            }
            if (File.Exists(path)) File.Replace(temporary,path,null);
            else File.Move(temporary,path);
        }

        public static Result Load(string path, Config config, string build, string referenceId)
        {
            if (!File.Exists(path)) return null;
            var saved=JsonUtility.FromJson<Envelope>(File.ReadAllText(path));
            if (saved==null || saved.version!=ProtocolVersion || saved.uri!=config.uri || saved.slot!=config.slot ||
                saved.build!=build || saved.reference_id!=referenceId || saved.calibration_id!=config.calibration_id ||
                saved.result==null || saved.result.type!="result" || string.IsNullOrWhiteSpace(saved.result.token))
                throw new InvalidDataException("Resolve unsent response first");
            return saved.result;
        }
    }

    public static Vector3 Point(float[] a, int at = 0) => new Vector3(a[at], a[at+1], a[at+2]);
    public static float[] Flatten(Matrix4x4 m)
    {
        var values = new float[16];
        for (int i = 0; i < 16; i++) values[i] = m[i/4, i%4];
        return values;
    }

    private static void CheckArray(float[] values, int length)
    {
        if (values == null || values.Length != length ||
            Array.Exists(values, f => float.IsNaN(f) || Mathf.Abs(f) > 20))
            throw new ArgumentException("Invalid study geometry");
    }

    public static Matrix4x4 WorldMatrix(float[] values)
    {
        CheckArray(values, 16);
        Matrix4x4 m = Matrix4x4.identity;
        for (int i=0;i<16;i++) m[i/4, i%4]=values[i];
        if ((m.GetRow(3)-new Vector4(0,0,0,1)).sqrMagnitude>1e-9f ||
            Mathf.Abs(m.determinant+1)>.001f)
            throw new ArgumentException("Expected metre transform with one handedness change");
        for (int i=0;i<3;i++)
            for (int j=0;j<=i;j++)
                if (Mathf.Abs(Vector4.Dot(m.GetColumn(i),m.GetColumn(j))-(i==j?1:0))>.001f)
                    throw new ArgumentException("Transform contains scale or shear");
        return m;
    }

    // Robot XYZ is right-handed and +Z up. Unity camera coordinates are left-handed.
    public static Matrix4x4 EyeFromBase(Vector3 eye, Vector3 look)
    {
        var forward = (look-eye).normalized;
        var right = Vector3.Cross(forward, Vector3.forward).normalized;
        if (right.sqrMagnitude < .99f) throw new ArgumentException("Invalid viewing direction");
        var up = Vector3.Cross(right, forward);
        Matrix4x4 m=Matrix4x4.identity;
        m.SetRow(0,new Vector4(right.x,right.y,right.z,-Vector3.Dot(eye,right)));
        m.SetRow(1,new Vector4(up.x,up.y,up.z,-Vector3.Dot(eye,up)));
        m.SetRow(2,new Vector4(forward.x,forward.y,forward.z,-Vector3.Dot(eye,forward)));
        return m;
    }

    // Both onsets use the same before-render proxy. A press becomes eligible
    // only after the first answer-prompt submission and release of previous keys.
    public sealed class Exposure
    {
        public readonly Result Record;
        private readonly Packet packet;
        private long previous;
        private bool needRelease;
        public Exposure(Packet p)
        {
            packet=p;
            Record=new Result { token=p.token };
        }
        public bool Started => Record.first_present_ns != 0;
        public bool Ended => Record.display_end_ns != 0;
        public bool Answered => Record.response_ns != 0;
        private long Elapsed(long ns) => ns - Record.first_present_ns;
        public bool ShouldHide(long ns) => Started && Elapsed(ns)>=packet.display_ms*1000000L;
        public bool Concluded(long ns) => Ended && (Answered || ns-Record.prompt_ns>=packet.deadline_ms*1000000L);
        public int Pose(long ns) => !packet.animated ? 8 : !Started ? 0 :
            Math.Max(0,Math.Min(16,(int)(Elapsed(ns)*17/(packet.display_ms*1000000L))));

        public bool Choose(string choice, long ns)
        {
            if (!Ended || ns<Record.prompt_ns || Concluded(ns) || Record.invalid_reason!="" ||
                !(choice=="L" || choice=="R" || choice=="N" || choice=="U")) return false;
            Record.answer=choice;
            Record.response_ns=ns;
            return true;
        }
        public bool Buttons(bool x, bool a, bool y, bool b, bool held, long ns)
        {
            int pressed=(x?1:0)+(a?1:0)+(y?1:0)+(b?1:0);
            if (pressed==0) { needRelease=held; return false; }
            bool blocked=needRelease;
            needRelease=true;
            if (!Ended) ++Record.early_count;
            if (pressed>1) ++Record.conflict_count;
            if (!Ended || blocked || pressed>1) return false;
            return Choose(x?"L":a?"R":y?"N":"U",ns);
        }

        public void Submitted(int displayedPose, long ns)
        {
            if (Ended) return;
            if (ns<=previous || displayedPose < -1 || displayedPose>16 || (!Started && displayedPose<0))
                throw new ArgumentException("Invalid submission order");
            if (!Started) Record.first_present_ns=ns;
            if (previous>0) Record.frame_gap_ms=Math.Max(Record.frame_gap_ms,(ns-previous)*1e-6f);
            previous=ns;
            if (displayedPose<0)
            {
                Record.display_end_ns=Record.prompt_ns=ns;
                Record.device_drop=(packet.animated ? 17 : 1)-Record.pose_count;
                if (Record.device_drop!=0) Record.invalid_reason="missing_preview_pose";
                else if (Elapsed(ns)<packet.display_ms*1000000L) Record.invalid_reason="short_exposure";
                return;
            }
            int i=Record.pose_count-1;
            if (i<0 || Record.pose_indices[i]!=displayedPose)
            {
                if ((packet.animated && displayedPose!=Record.pose_count) ||
                    (!packet.animated && displayedPose!=8)) Record.invalid_reason="missing_preview_pose";
                Record.pose_indices.Add(displayedPose);
                Record.pose_first_ns.Add(ns);
                Record.pose_last_ns.Add(ns);
                Record.pose_frames.Add(0);
                Record.pose_count++;
                i++;
            }
            Record.pose_last_ns[i]=ns;
            Record.pose_frames[i]++;
            Record.displayed_frames++;
        }
    }
}
