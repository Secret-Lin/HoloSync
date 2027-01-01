using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;

/// <summary>Protocol 4 is a response-only replay study. No task, pose or actuator messages.</summary>
public static class QuestGazeProtocol
{
    public const int MaxMessage=8*1024*1024;
    public const long Tick=100000000L, Gap=12*Tick, Deadline=80*Tick;
    public const string Poll="{\"type\":\"poll\"}";
    public static bool Hex(string v)
    {
        if (v==null || v.Length!=32) return false;
        foreach (char c in v) if (!Uri.IsHexDigit(c)) return false;
        return true;
    }
    [Serializable] public sealed class Header { public int version; }
    [Serializable] public sealed class Config
    {
        public int version;
        public string uri, slot, code;
        public static Config Load(string path)
        {
            var c=JsonUtility.FromJson<Config>(File.ReadAllText(path));
            if (c==null || c.version!=4 || !Hex(c.code) || string.IsNullOrWhiteSpace(c.slot) ||
                c.slot.Length>64 || !Uri.TryCreate(c.uri,UriKind.Absolute,out var u) ||
                (u.Scheme!="ws" && u.Scheme!="wss") || !string.IsNullOrEmpty(u.UserInfo) || u.Port==8765)
                throw new InvalidDataException("Invalid study settings");
            return c;
        }
        public string Hello(string build,bool synthetic,Result pending)
        {
            return JsonUtility.ToJson(new Greeting {slot=slot,code=code,build=build,
                synthetic=synthetic,pending_token=pending?.token ?? ""});
        }
    }
    [Serializable] private sealed class Greeting
    {
        public string type="hello",slot,code,build,pending_token;
        public int version=4;
        public bool synthetic;
    }
    [Serializable] private sealed class Request { public string type,token; }
    [Serializable] private sealed class Load
    {
        public string type="frames",token,stage;
        public int offset;
    }
    [Serializable] public sealed class Packet
    {
        public string type,token,message,stage;
        public bool practice,banner;
        public int index,total,block,offered,look_frames,offset;
        public string[] images;
        public void CheckTrial()
        {
            if (type!="trial" || !Hex(token) || total!=21 || index<1 || index>total ||
                practice!=(index<=3) || block!=(practice ? 0 : 1+(index-4)/6) ||
                offered<1 || offered>3 || (look_frames!=8 && look_frames!=15))
                throw new InvalidDataException("Invalid study item");
        }
        public bool HasRating => index==9 || index==15 || index==21;
        public string Begin() => JsonUtility.ToJson(new Request {type="begin",token=token});
        public string Alternate() => JsonUtility.ToJson(new Request {type="alternate",token=token});
        public string Frames(string part,int start) =>
            JsonUtility.ToJson(new Load {token=token,stage=part,offset=start});
        public int Count(string part) => part=="b" ? look_frames :
            part=="a" || part=="c" ? 61 : throw new InvalidDataException("Unknown clip");
        public void Match(string kind,Packet item)
        {
            if (type!=kind || token!=item.token) throw new InvalidDataException("Unexpected study reply");
        }
        public void CheckFrames(Packet item,string part,int start)
        {
            Match("frames",item);
            if (stage!=part || offset!=start || images==null || images.Length<1 || images.Length>4 ||
                start+images.Length>item.Count(part))
                throw new InvalidDataException("Invalid frame sequence");
        }
    }

    [Serializable] public sealed class Result
    {
        public string type="result",token,state="ok",intention="",first="",follow="";
        public long[] a=Array.Empty<long>(), b=Array.Empty<long>(), c=Array.Empty<long>();
        public long intention_prompt_ns,intention_ns,first_prompt_ns,first_ns,follow_prompt_ns,follow_ns,notice_ns;
        public int dropped,ease,effort;
    }

    // All recorded times use Unity's monotonic clock. Submission times are
    // before-render proxies, not optical display times or gaze measurements.
    public sealed class Playback
    {
        public readonly Packet Item;
        public readonly Result Record;
        public string Part {get;private set;}
        public long Prompt {get;private set;}
        public bool Answered {get;private set;}
        private long[] stamps;
        private int next;
        public Playback(Packet item)
        {
            item.CheckTrial();
            Item=item;
            Record=new Result {token=item.token};
        }
        public void StartClip(string part)
        {
            if (!((part=="a" && Part==null) || (part=="b" && Part=="a" && Answered) ||
                (part=="c" && Part=="b" && Answered && Record.first=="request")))
                throw new InvalidOperationException("Unexpected clip");
            stamps=new long[Item.Count(part)];
            if (part=="a") Record.a=stamps;
            else if (part=="b") Record.b=stamps;
            else Record.c=stamps;
            next=0;
            Prompt=0;
            Answered=false;
            Part=part;
        }

        // -2 retain previous scene, -1 open the response prompt, >=0 submit the indexed frame.
        public int Submit(long ns)
        {
            if (Prompt!=0 || stamps==null || ns<1) return -2;
            if (next==0 && ((Part=="b" && ns<Record.intention_ns+Gap) ||
                (Part=="c" && ns<Record.first_ns))) return -2;
            int i=next==0 ? 0 : (int)Math.Min(stamps.Length,(ns-stamps[0])/Tick);
            if (i<next) return -2;
            Record.dropped+=i-next;
            if (i==stamps.Length)
            {
                Prompt=ns;
                if (Part=="a") Record.intention_prompt_ns=ns;
                else if (Part=="b") Record.first_prompt_ns=ns;
                else Record.follow_prompt_ns=ns;
                return -1;
            }
            stamps[i]=ns;
            next=i+1;
            return i;
        }
        public bool Notice(long ns)
        {
            if (Part!="b" || next==0 || ns<stamps[0] || Answered || Record.notice_ns!=0 ||
                (Prompt!=0 && ns>=Prompt+Deadline)) return false;
            Record.notice_ns=ns;
            return true;
        }
        public bool Respond(string key,long ns)
        {
            if (Answered || Prompt==0 || ns<Prompt || ns<Record.notice_ns) return false;
            if (ns>=Prompt+Deadline) key="timeout";
            else if (!(key=="unsure" || key=="wait" || (key=="request" && Part=="b") ||
                (key=="H1" && (Item.offered&1)!=0) || (key=="H2" && (Item.offered&2)!=0))) return false;
            if (Part=="a") { Record.intention=key; Record.intention_ns=ns; }
            else if (Part=="b") { Record.first=key; Record.first_ns=ns; }
            else { Record.follow=key; Record.follow_ns=ns; }
            Answered=true;
            return true;
        }
    }

    // A retry is only valid for the same endpoint, enrollment secret and build.
    // No credential or image is written to the response journal.
    [Serializable] public sealed class Journal
    {
        public string identity;
        public Result result;
        private static string Id(Config c,string build)
        {
            using var sha=SHA256.Create();
            return Convert.ToBase64String(sha.ComputeHash(Encoding.UTF8.GetBytes(JsonUtility.ToJson(c)+"\n"+build)));
        }
        public static void Save(string path,Config c,string build,Result result)
        {
            var json=JsonUtility.ToJson(new Journal {identity=Id(c,build),result=result});
            byte[] bytes=Encoding.UTF8.GetBytes(json);
            using(var f=new FileStream(path+".tmp",FileMode.Create,FileAccess.Write,FileShare.None))
            {
                f.Write(bytes,0,bytes.Length);
                f.Flush(true);
            }
            if (File.Exists(path)) File.Replace(path+".tmp",path,null);
            else File.Move(path+".tmp",path);
        }
        public static Result Load(string path,Config c,string build)
        {
            if (!File.Exists(path)) return null;
            var saved=JsonUtility.FromJson<Journal>(File.ReadAllText(path));
            if (saved==null || saved.identity!=Id(c,build) || saved.result==null ||
                !Hex(saved.result.token) || saved.result.type!="result")
                throw new InvalidDataException("Check pending response assignment");
            return saved.result;
        }
    }
}
