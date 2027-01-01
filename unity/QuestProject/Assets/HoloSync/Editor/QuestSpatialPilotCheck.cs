using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using static QuestSpatialProtocol;

/// <summary>Explicit Editor-only Play Mode end-to-end check against a local synthetic slot.</summary>
public static class QuestSpatialPilotCheck
{
    private const string Session="HoloSync.SpatialPilotCheck.Started";
    public static void Run()
    {
        try
        {
            if (!Application.isBatchMode || Environment.GetEnvironmentVariable("HOLOSYNC_SPATIAL_AUTO")!="1")
                throw new InvalidOperationException("Requires batch mode and HOLOSYNC_SPATIAL_AUTO=1");
            string file=Environment.GetEnvironmentVariable("HOLOSYNC_IMMERSION_CONFIG");
            var config=Config.Load(file);
            string path=Path.Combine(Path.GetDirectoryName(file),config.PendingName);
            if (!new Uri(config.uri).IsLoopback || File.Exists(path) || File.Exists(path+".tmp"))
                throw new InvalidDataException("Use an empty response directory with a fresh loopback test slot");
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            Timing();
            ImmediateTiming();
            SessionState.SetString(Session,DateTime.UtcNow.Ticks.ToString());
            Subscribe();
            EditorApplication.EnterPlaymode();
        }
        catch (Exception e) { Debug.LogException(e); Exit(1); }
    }
    [InitializeOnLoadMethod]
    private static void Subscribe()
    {
        if (!Application.isBatchMode || SessionState.GetString(Session,"")=="") return;
        EditorApplication.update-=Check;
        EditorApplication.update+=Check;
    }
    private static void Check()
    {
        try
        {
            var start=new DateTime(long.Parse(SessionState.GetString(Session,"0")),DateTimeKind.Utc);
            var age=(DateTime.UtcNow-start).TotalSeconds;
            if (age>480) throw new TimeoutException("Spatial Play Mode session");
            if (!EditorApplication.isPlaying) return;
            var pilot=UnityEngine.Object.FindFirstObjectByType<QuestSpatialPilot>();
            if (!pilot)
            {
                if (age>60) throw new InvalidOperationException("Pilot did not start in the empty scene");
                return;
            }
            if (pilot.Error) throw new InvalidOperationException("Pilot reported an error");
            if (!pilot.Complete) return;
            int count=pilot.Immediate ? 40 : 52;
            if (pilot.Acknowledged!=count || pilot.Submitted!=3*count || !pilot.Retried)
                throw new InvalidOperationException($"Expected fresh slot, {count} responses and {3*count} poses, observed {pilot.Acknowledged} / {pilot.Submitted}");
            string mode=pilot.Immediate ? "immediate v6" : "spatial v5";
            Debug.Log($"PASS Quest {mode} Play Mode / {count} ACK / {3*count} poses / journal resend / synthetic eyes and clock");
            Exit(0);
        }
        catch (Exception e) { Debug.LogException(e); Exit(1); }
    }
    private static void Exit(int code)
    {
        SessionState.EraseString(Session);
        EditorApplication.update-=Check;
        EditorApplication.Exit(code);
    }
    private static void Timing()
    {
        var item=new Trial {type="trial",token=new string('a',32),index=1,total=52,practice=true,
            block=0,mode="T0",question="Q1",frame_ms=1200,deadline_ms=8000,eye=new float[3],
            look_at=new float[3],points=new float[126],cues=new float[6],cubes=new float[44]};
        var head=new GameObject("Offline timing fixture");
        try
        {
            var e=new Exposure(item,Matrix4x4.identity);
            long t=10000000000L;
            for (int i=0;i<=360;i++)
            {
                var h=head.transform;
                int f=e.Submit(t,h,h,h);
                if (f!=(i%120==0 ? i/120 : -1)) throw new InvalidDataException("Pose timing");
                if (i==3 && e.Respond(t,true,false,false,false)) throw new InvalidDataException("Premature answer");
                t+=10*Ms;
            }
            if (e.Respond(t,true,true,false,false) || e.Record.early!=1 || e.Record.conflicts!=1 ||
                !e.Respond(e.Record.prompt_ns+8000*Ms,false,true,false,false) ||
                e.Record.answer!="timeout" || e.Respond(t,true,false,false,false) || e.Record.heads.Count!=36)
                throw new InvalidDataException("Answer lock or evidence timing");
            item.points[1]=1f;
            try { item.Check(); }
            catch (InvalidDataException) { return; }
            throw new InvalidDataException("Invalid T0 packet allowed");
        }
        finally { UnityEngine.Object.DestroyImmediate(head); }
    }

    private static void ImmediateTiming()
    {
        var item=new Trial {type="trial",token=new string('b',32),total=40,
            mode="T2",question="Q1",frame_ms=1200,deadline_ms=3600,eye=new float[3],
            look_at=new float[3],points=new float[126],cues=new float[6],cubes=new float[48]};
        for (int i=1;i<=40;i++)
        {
            item.index=i;
            item.practice=i<=4;
            item.block=i<=4 ? 0 : i<=22 ? 1 : 2;
            item.Check(6);
            if (item.HasRating!=(i==22 || i==40)) throw new InvalidDataException("Incorrect v6 rating break");
        }
        void Reject(int version)
        {
            try { item.Check(version); }
            catch (InvalidDataException) { return; }
            throw new InvalidDataException("Invalid immediate packet allowed");
        }
        Reject(5);
        item.mode="T1"; Reject(6);
        item.mode="T3"; item.question="Q2"; item.cues=new float[18]; Reject(6);
        item.question="Q1"; item.cues=new float[6]; item.deadline_ms=8000; Reject(6);
        item.deadline_ms=3600;
        var head=new GameObject("Immediate timing fixture");
        try
        {
            var h=head.transform;
            const long t=10000000000L, end=t+3600*Ms;
            foreach (long press in new[]{t+1,end-1,end,end+100*Ms,0})
            {
                var e=new Exposure(item,Matrix4x4.identity,6);
                if (e.Respond(t-1,true,false,false,false) || e.Submit(t,h,h,h)!=0 ||
                    e.Respond(t,true,true,false,false) || e.Record.early!=1 || e.Record.conflicts!=1)
                    throw new InvalidDataException("Unexpected early or simultaneous choice");
                if (press==t+1 && !e.Respond(press,false,true,false,false))
                    throw new InvalidDataException("Failed to accept first button");
                if (e.Submit(t+1210*Ms,h,h,h)!=1 || e.Submit(t+2420*Ms,h,h,h)!=2)
                    throw new InvalidDataException("First choice truncated preview");
                if (press>t+1 && !e.Respond(press,false,true,false,false))
                    throw new InvalidDataException("Immediate deadline failed");
                if (e.Record.state!="interrupted" || (press!=0 && e.Respond(press+1,true,false,false,false)) ||
                    e.Submit(end+110*Ms,h,h,h)!=3 || e.Record.state!="ok" || e.Record.prompt_ns!=end+110*Ms ||
                    e.Respond(end+120*Ms,true,false,false,false))
                    throw new InvalidDataException("Invalid exposure completion or answer overwrite");
                bool timedOut=press==0 || press>=end;
                if (e.Record.answer!=(timedOut ? "timeout" : "A") || e.Record.response_ns!=(timedOut ? end : press))
                    throw new InvalidDataException("Deadline incorrectly follows final onset");
            }
            Debug.Log("PASS Quest immediate v6 timing / strict deadline / first button / interrupted exposure / isolation");
        }
        finally { UnityEngine.Object.DestroyImmediate(head); }
    }
}
