using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using UnityEngine;

/// <summary>Observation only. v5 uses a delayed prompt, v6 records the first in-preview choice.</summary>
public static class QuestSpatialProtocol
{
    public const string Poll="{\"type\":\"poll\"}";
    public const string PendingFile="spatial-v5-pending.json";
    public const string ImmediatePendingFile="immediate-v6-pending.json";
    public const long Ms=1000000L;
    private static bool Hex(string text,int length) =>
        text!=null && text.Length==length && Regex.IsMatch(text,@"\A[0-9a-f]+\z");

    [Serializable] public sealed class Config
    {
        public int version;
        public string uri, slot, code, bank;
        public string PendingName => version==6 ? ImmediatePendingFile : PendingFile;
        public static Config Load(string path)
        {
            var c=JsonUtility.FromJson<Config>(File.ReadAllText(path));
            if (c==null || (c.version!=5 && c.version!=6) || !Hex(c.code,32) || !Hex(c.bank,64) ||
                !Regex.IsMatch(c.slot ?? "",(c.version==6 ? @"\AI" : @"\AS")+@"(?:0[1-9]|[1-9][0-9]{1,2})\z") ||
                !Uri.TryCreate(c.uri,UriKind.Absolute,out var url) ||
                (url.Scheme!="ws" && url.Scheme!="wss") || !string.IsNullOrEmpty(url.UserInfo) ||
                url.Port==8765)
                throw new InvalidDataException("Invalid spatial study settings");
            return c;
        }
        public string Hello(string build,Result pending) => JsonUtility.ToJson(new Greeting {
            version=version,slot=slot,code=code,bank=bank,build=build,pending_token=pending?.token ?? ""
        });
    }

    [Serializable] private sealed class Greeting
    {
        public string type="hello",slot,code,bank,build,pending_token;
        public int version;
    }
    [Serializable] private sealed class StartRequest { public string type="begin",token; }
    [Serializable] public sealed class Reply
    {
        public string type,token,message,feedback;
        public bool complete;
    }

    [Serializable] public sealed class Trial
    {
        public string type,token,mode,question;
        public int index,total,block,color,frame_ms,deadline_ms;
        public bool practice;
        public float[] eye,look_at,points,cues,cubes;
        public bool Immediate => total==40;
        public int BlockSize => Immediate ? 18 : 12;
        public bool HasRating => !practice && (index-4)%BlockSize==0;
        public string Begin() => JsonUtility.ToJson(new StartRequest {token=token});

        private static bool Valid(float[] values,int size)
        {
            if (values==null || values.Length!=size) return false;
            foreach (float v in values) if (float.IsNaN(v) || Math.Abs(v)>10f) return false;
            return true;
        }

        public void Check(int version=5)
        {
            if ((version!=5 && version!=6) || type!="trial" || !Hex(token,32) ||
                total!=(version==6 ? 40 : 52) || index<1 || index>total ||
                practice!=(index<=4) || block!=(practice ? 0 : (index-5)/BlockSize+1) ||
                (Immediate && (question!="Q1" || (mode!="T2" && mode!="T3"))) ||
                (mode!="T0" && mode!="T1" && mode!="T2" && mode!="T3") ||
                (question!="Q1" && question!="Q2") || color<0 || color>2 ||
                frame_ms!=1200 || deadline_ms!=(Immediate ? 3600 : 8000) || !Valid(eye,3) || !Valid(look_at,3) ||
                !Valid(points,126) || !Valid(cues,question=="Q1" ? 6 : 18) ||
                !(Valid(cubes,44) || Valid(cubes,48)))
                throw new InvalidDataException("Malformed spatial trial");
            for (int i=3;i<cubes.Length;i+=4)
                if (cubes[i]!=0 && cubes[i]!=1 && cubes[i]!=2)
                    throw new InvalidDataException("Invalid cube color");
            if (mode=="T0")
                for (int f=0;f<3;f++)
                    for (int i=0;i<24;i++)
                        if (points[42*f+i]!=0)
                            throw new InvalidDataException("Unexpected arm information");
        }
    }

    [Serializable] public sealed class Head
    {
        public long ns;
        public int frame;
        public float[] center,rotation,left,right;
        private static float[] Position(Transform t)
        {
            var v=t.position;
            return new[]{v.x,v.y,v.z};
        }
        public Head(long time,int frame,Transform eye,Transform leftEye,Transform rightEye)
        {
            ns=time;
            this.frame=frame;
            center=Position(eye);
            var q=eye.rotation;
            rotation=new[]{q.x,q.y,q.z,q.w};
            left=Position(leftEye);
            right=Position(rightEye);
        }
    }
    [Serializable] public sealed class Result
    {
        public string type="result",token,state="interrupted",answer="";
        public long[] onsets_ns=new long[3];
        public long prompt_ns,response_ns;
        public int[] frame_counts=new int[3];
        public int early,conflicts,ease,effort;
        public float max_gap_ms;
        public bool tracked=true;
        public float[] world_from_base=new float[16];
        public List<Head> heads=new List<Head>(48);
    }

    /// <summary>Monotonic before-render timing. Never infer gaze or photon timing.</summary>
    public sealed class Exposure
    {
        public readonly Result Record;
        private readonly Trial trial;
        private int frame=-1;
        private long last;
        public Exposure(Trial item,Matrix4x4 matrix,int version=5)
        {
            item.Check(version);
            trial=item;
            Record=new Result {token=item.token};
            for (int r=0;r<4;r++)
                for (int c=0;c<4;c++)
                    Record.world_from_base[r*4+c]=matrix[r,c];
        }

        // Each pose receives its full duration even after a slow frame. A gap
        // remains observable to the analyst through max_gap_ms and counts.
        // -1 keeps the current pose, 0..2 starts a pose, 3 closes the preview.
        public int Submit(long ns,Transform eye,Transform left,Transform right)
        {
            if (frame>=3 || ns<=last) return -1;
            if (last>0) Record.max_gap_ms=Math.Max(Record.max_gap_ms,(ns-last)/(float)Ms);
            last=ns;
            bool changed=frame<0 || ns-Record.onsets_ns[frame]>=trial.frame_ms*Ms;
            if (changed)
            {
                if (++frame==3)
                {
                    Record.prompt_ns=ns;
                    if (trial.Immediate)
                    {
                        // A late render may move the end of the preview, never
                        // the response deadline. A lost exposure stays interrupted.
                        Respond(ns,false,false,false,false);
                        Record.state="ok";
                    }
                    return 3;
                }
                Record.onsets_ns[frame]=ns;
            }
            Record.frame_counts[frame]++;
            var heads=Record.heads;
            if (changed || ns-heads[heads.Count-1].ns>=100*Ms)
                heads.Add(new Head(ns,frame,eye,left,right));
            return changed ? frame : -1;
        }

        // v6 opens at the first submitted pose. v5 opens after the last pose.
        // Only a new, unambiguous button-down can lock a choice.
        public bool Respond(long ns,bool x,bool a,bool y,bool b)
        {
            if (Record.response_ns!=0) return false;
            int keys=(x?1:0)+(a?1:0)+(y?1:0)+(b?1:0);
            if (keys>1) Record.conflicts++;
            long start=trial.Immediate ? Record.onsets_ns[0] : Record.prompt_ns;
            if (start==0 || ns<start)
            {
                if (keys>0) Record.early++;
                return false;
            }
            long deadline=start+trial.deadline_ms*Ms;
            if (ns>=deadline) Record.answer="timeout";
            else if (keys==1) Record.answer=x ? "X" : a ? "A" : y ? "Y" : "B";
            else return false;
            Record.response_ns=trial.Immediate ? Math.Min(ns,deadline) : ns;
            if (!trial.Immediate) Record.state="ok";
            return true;
        }
    }

    // Bind the journal to participant, bank, credential, build and endpoint.
    // Interrupted exposures are persisted before the first pose can appear.
    [Serializable] public sealed class Journal
    {
        public string id;
        public Result result;
        private static string Identity(Config c,string build)
        {
            using var sha=SHA256.Create();
            return Convert.ToBase64String(sha.ComputeHash(Encoding.UTF8.GetBytes(JsonUtility.ToJson(c)+"\n"+build)));
        }
        public static void Save(string path,Config c,string build,Result record)
        {
            var saved=new Journal {id=Identity(c,build),result=record};
            byte[] bytes=Encoding.UTF8.GetBytes(JsonUtility.ToJson(saved));
            using (var stream=new FileStream(path+".tmp",FileMode.Create,FileAccess.Write,FileShare.None))
            {
                stream.Write(bytes,0,bytes.Length);
                stream.Flush(true);
            }
            if (File.Exists(path)) File.Replace(path+".tmp",path,null);
            else File.Move(path+".tmp",path);
        }
        private static Result Read(string path,Config c,string build)
        {
            if (!File.Exists(path)) return null;
            var saved=JsonUtility.FromJson<Journal>(File.ReadAllText(path));
            if (saved==null || saved.id!=Identity(c,build) || saved.result==null ||
                saved.result.type!="result" || !Hex(saved.result.token,32) ||
                (saved.result.state!="interrupted" && saved.result.state!="ok"))
                throw new InvalidDataException("Spatial pending response belongs to another session");
            return saved.result;
        }
        public static Result Load(string path,Config c,string build)
        {
            var current=Read(path,c,build);
            string tmp=path+".tmp";
            if (!File.Exists(tmp)) return current;
            // A power cut may have left the completed response staged over
            // the interrupted marker. Never mix tokens or participant slots.
            var staged=Read(tmp,c,build);
            if (staged==null || (current!=null && (staged.token!=current.token ||
                (current.state=="ok" && (staged.state!="ok" || staged.answer!=current.answer ||
                 staged.response_ns!=current.response_ns)))))
                throw new InvalidDataException("Conflicting spatial responses");
            if (current==null) File.Move(tmp,path);
            else File.Replace(tmp,path,null);
            return staged;
        }
    }
}
