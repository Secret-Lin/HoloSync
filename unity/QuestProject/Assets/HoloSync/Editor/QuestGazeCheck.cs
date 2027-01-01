using System;
using System.IO;
using System.Threading;
using UnityEngine;
using static QuestGazeProtocol;

/// <summary>Batch-only synthetic loopback. Never loads a scene, headset or robot interface.</summary>
public static class QuestGazeCheck
{
    private const string Build="unity-editor-v4-synthetic";
    private static void Check(bool ok,string reason)
    {
        if (!ok) throw new InvalidDataException(reason);
    }
    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Batch only");
        try
        {
            SelfTest();
            string[] args=Environment.GetCommandLineArgs();
            int pos=Array.IndexOf(args,"-gazeConfig");
            if (pos>=0) Loopback(args[pos+1]);
            else Debug.Log("PASS Quest gaze v4 timing checks only");
            UnityEditor.EditorApplication.Exit(0);
        }
        catch (Exception e) { Debug.LogException(e); UnityEditor.EditorApplication.Exit(1); }
    }
    private static void SelfTest()
    {
        var p=new Packet {type="trial",token=new string('a',32),index=1,total=21,practice=true,
            block=0,offered=2,look_frames=8};
        var e=new Playback(p);
        long ns=10000000000L;
        e.StartClip("a");
        Check(e.Submit(ns)==0 && e.Submit(ns+Tick/2)==-2 && !e.Notice(ns+1),"Early evidence");
        Check(e.Submit(ns+2*Tick)==2 && e.Record.dropped==1 && e.Record.a[1]==0,"Missing frame");
        Check(!e.Respond("wait",ns+4*Tick) && e.Submit(ns+61*Tick)==-1,"Early answer");
        Check(!e.Respond("H1",e.Prompt+Tick) && !e.Respond("request",e.Prompt+Tick),"Disabled answer");
        Check(e.Respond("H2",e.Prompt+Tick) && !e.Respond("wait",e.Prompt+2*Tick),"Answer lock");
        e.StartClip("b");
        ns=e.Record.intention_ns+Gap;
        Check(e.Submit(ns-1)==-2 && !e.Notice(ns-1) && e.Submit(ns)==0,"Gap");
        Check(e.Submit(ns+8*Tick)==-1 && e.Notice(ns+9*Tick) && !e.Notice(ns+10*Tick),"Notice lock");
        Check(!e.Respond("",e.Prompt+Deadline-1) && e.Respond("request",e.Prompt+Deadline) &&
            e.Record.first=="timeout","Timeout at deadline");
        bool rejected=false;
        try { e.StartClip("c"); }
        catch (InvalidOperationException) { rejected=true; }
        Check(rejected,"Alternate without request");
        using var images=new QuestGazeFrames(1);
        rejected=false;
        try { images.Add("AAAA"); }
        catch (InvalidDataException) { rejected=true; }
        Check(rejected,"Unvalidated frame");
    }

    private static void Loopback(string file)
    {
        var config=Config.Load(file);
        var endpoint=new Uri(config.uri);
        Check(endpoint.IsLoopback,"Only loopback is allowed");
        string journal=Path.Combine(Application.temporaryCachePath,"gaze-test-"+Guid.NewGuid().ToString("N")+".json");
        var viewer=new GameObject("Synthetic gaze replay");
        using var ui=new QuestGazeView(viewer.transform);
        QuestImmersionLink link=null;
        Packet Read()
        {
            var watch=System.Diagnostics.Stopwatch.StartNew();
            while (watch.Elapsed.TotalSeconds<60)
            {
                if (link.Take(out var text))
                {
                    var p=JsonUtility.FromJson<Packet>(text);
                    Check(p!=null && p.type!="error","Service rejected synthetic observer");
                    return p;
                }
                Check(!link.Lost,"Observer link lost");
                Thread.Sleep(2);
            }
            throw new TimeoutException("Observer socket reply");
        }
        Packet Ask(string json)
        {
            _=link.Send(json);
            return Read();
        }
        Packet Open(Result saved)
        {
            link=new QuestImmersionLink(MaxMessage);
            _=link.Open(endpoint,config.Hello(Build,true,saved));
            return Read();
        }
        int decoded=0,alternates=0;
        long now=100000000000L;
        QuestGazeFrames Fetch(Packet p,string part)
        {
            var clip=new QuestGazeFrames(p.Count(part));
            try
            {
                while (!clip.Full)
                {
                    var chunk=Ask(p.Frames(part,clip.Count));
                    chunk.CheckFrames(p,part,clip.Count);
                    foreach (var image in chunk.images) { clip.Add(image); decoded++; }
                }
                return clip;
            }
            catch { clip.Dispose(); throw; }
        }
        void Play(Playback e,string part,QuestGazeFrames clip,string choice)
        {
            e.StartClip(part);
            ui.ShowClip(part);
            for (int i=0;i<clip.Count;i++)
            {
                Check(e.Submit(now)==i,"Frame sequence");
                ui.Picture(clip[i]);
                if (part=="b" && i==2 && e.Item.index%2==1) Check(e.Notice(now),"Change notice");
                now+=Tick;
            }
            Check(e.Submit(now)==-1,"Answer prompt");
            ui.Answer(e);
            now+=4*Tick;
            Check(e.Respond(choice,now),"Synthetic choice");
        }
        try
        {
            var p=Open(null);
            for(int i=1;i<=21;i++)
            {
                for (int j=0;j<100 && p.type=="wait";j++)
                {
                    Thread.Sleep(250);
                    p=Ask(Poll);
                }
                p.CheckTrial();
                Check(p.index==i,"Requires a fresh Editor slot");
                var e=new Playback(p);
                string choice=(p.offered&1)!=0 ? "H1" : "H2";
                bool request=i%2==1;
                using (var initial=Fetch(p,"a"))
                using (var revisit=Fetch(p,"b"))
                {
                    ui.Ready(p);
                    Ask(p.Begin()).Match("go",p);
                    Play(e,"a",initial,choice);
                    ui.Fixate();
                    now+=Gap;
                    Play(e,"b",revisit,request ? "request" : "wait");
                }
                if (request)
                {
                    Ask(p.Alternate()).Match("load",p);
                    now+=10*Tick;
                    using var alt=Fetch(p,"c");
                    Play(e,"c",alt,choice);
                    alternates++;
                }
                Check(e.Record.dropped==0,"Synthetic frame dropped");
                Journal.Save(journal,config,Build,e.Record);
                if (p.HasRating)
                {
                    ui.Rating(true,4); ui.Rating(false,2);
                    e.Record.ease=4;
                    e.Record.effort=2;
                    Journal.Save(journal,config,Build,e.Record);
                }
                var saved=Journal.Load(journal,config,Build);
                Check(JsonUtility.ToJson(saved)==JsonUtility.ToJson(e.Record),"Response journal changed");
                if (i==1)
                {
                    bool rejected=false;
                    try { Journal.Load(journal,config,"different-build"); }
                    catch(InvalidDataException) { rejected=true; }
                    Check(rejected,"Cross-build recovery");
                    link.Dispose();
                    Thread.Sleep(600);
                    Open(saved).Match("resend",p);
                }
                Ask(JsonUtility.ToJson(saved)).Match("ack",p);
                File.Delete(journal);
                Debug.Log($"Gaze v4 item {i}/21 / decoded {decoded} frames");
                p=Ask(Poll);
                now+=20*Tick;
            }
            Check(p.type=="complete" && alternates==11,"Completion");
            Debug.Log($"PASS Quest gaze v4 / 21 synthetic trials / {alternates} alternatives / {decoded} PNGs / resend / complete");
        }
        finally
        {
            link?.Dispose();
            ui.Dispose();
            UnityEngine.Object.DestroyImmediate(viewer);
            if (File.Exists(journal)) File.Delete(journal);
        }
    }
}
