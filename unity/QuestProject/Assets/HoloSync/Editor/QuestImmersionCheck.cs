using System;
using System.IO;
using System.Linq;
using UnityEngine;
using static QuestImmersionProtocol;

/// <summary>Batch only. Synthetic view and optional loopback exchange, no XR or physical I/O.</summary>
public static class QuestImmersionCheck
{
    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Batch only");
        try
        {
            string[] args=Environment.GetCommandLineArgs();
            int pos=Array.IndexOf(args,"-immersionPackets");
            var trials=pos>=0 ? File.ReadLines(args[pos+1]).Where(l=>!string.IsNullOrWhiteSpace(l))
                .Select(s=>JsonUtility.FromJson<Packet>(s)).ToArray() : new[]{Fixture()};
            Check(trials.Length>0,"Need trial fixture");
            var holder=new GameObject("Study test");
            var view=new QuestImmersionView(holder.transform, holder.transform, "");
            try
            {
                var sample=trials[0];
                foreach (var p in trials)
                {
                    p.Check();
                    var m=EyeFromBase(Point(p.eye),Point(p.look_at));
                    WorldMatrix(Flatten(m));
                    Check(m.MultiplyPoint3x4(Point(p.eye)).sqrMagnitude<1e-8f,"Reference eye");
                    view.Prepare(p,m);
                    view.Fixate();
                    view.Present(p.animated?0:8);
                    view.Present(-1);
                }
                bool prevAnimated=sample.animated, prevPanel=sample.panel;
                foreach(bool panel in new[]{false,true})
                foreach(bool animated in new[]{false,true})
                {
                    sample.panel=panel; sample.animated=animated;
                    var m=EyeFromBase(Point(sample.eye),Point(sample.look_at));
                    view.Prepare(sample,m);
                    var e=new Exposure(sample);
                    const long start=2000000000L;
                    e.Submitted(e.Pose(start),start);
                    Check(!e.Buttons(true,false,false,false,true,start+500000) && e.Record.early_count==1,
                        "No response during animation");
                    for (int i=1;i<=sample.display_ms;i++)
                    {
                        long t=start+i*1000000L;
                        int frame=e.ShouldHide(t)?-1:e.Pose(t);
                        if (i<sample.display_ms) Check(!e.Concluded(t) && (animated||frame==8),"Full exposure");
                        view.Present(frame);
                        e.Submitted(frame,t);
                    }
                    long prompt=start+sample.display_ms*1000000L;
                    Check(e.Record.prompt_ns==prompt && !e.Concluded(prompt) && e.Record.device_drop==0 &&
                        e.Record.pose_count==(animated?17:1) && e.Record.pose_frames.Sum()==e.Record.displayed_frames &&
                        e.Record.pose_indices.SequenceEqual(animated?Enumerable.Range(0,17):new[]{8}),"Pose audit");
                    Check(!e.Buttons(false,true,false,false,true,prompt+1000),"Require release");
                    e.Buttons(false,false,false,false,false,prompt+2000);
                    Check(!e.Buttons(true,true,false,false,true,prompt+3000) && e.Record.conflict_count==1,"Ambiguous keys");
                    e.Buttons(false,false,false,false,false,prompt+4000);
                    Check(e.Buttons(true,false,false,false,true,prompt+5000) && !e.Choose("R",prompt+6000) &&
                        e.Concluded(prompt+7000) && e.Record.answer=="L" && e.Record.confidence==0,"First choice lock");
                    var empty=new Exposure(sample);
                    empty.Submitted(empty.Pose(start),start);
                    empty.Submitted(-1,start+sample.display_ms*1000000L);
                    long end=prompt+sample.deadline_ms*1000000L;
                    Check(!empty.Choose("U",end) && empty.Concluded(end) && empty.Record.answer=="T","Timeout");
                    Check((empty.Record.invalid_reason!="")==animated,"Missing frames");
                }
                sample.animated=prevAnimated;sample.panel=prevPanel;
                bool rejected=false;
                try { WorldMatrix(Flatten(Matrix4x4.identity)); } catch(ArgumentException) { rejected=true; }
                Check(rejected,"Reject handedness error");
                Debug.Log($"PASS Observer study: {trials.Length} packets, 4 conditions, timing, response lock, omission, missing poses, coordinates");
            }
            finally { view.Dispose();UnityEngine.Object.DestroyImmediate(holder); }
            if (Array.IndexOf(args,"-immersionPixels")>=0)
                Pixels(Path.GetDirectoryName(args[pos+1]),trials);
            int wire=Array.IndexOf(args,"-immersionWire");
            if (wire>=0) Loopback(args[wire+1]);
            UnityEditor.EditorApplication.Exit(0);
        }
        catch (Exception ex) { Debug.LogException(ex); UnityEditor.EditorApplication.Exit(1); }
    }

    // Render the same runtime view from a single Editor eye. No live scene or passthrough.
    private static void Pixels(string path, Packet[] packets)
    {
        const int w=1280,h=720;
        var scene=UnityEditor.SceneManagement.EditorSceneManager.NewPreviewScene();
        var eye=new GameObject("Observer reference eye");
        UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(eye,scene);
        var cam=eye.AddComponent<Camera>();
        cam.cameraType=CameraType.Preview;cam.scene=scene;
        cam.overrideSceneCullingMask=UnityEditor.SceneManagement.EditorSceneManager.GetSceneCullingMask(scene);
        cam.stereoTargetEye=StereoTargetEyeMask.None;cam.cullingMask=~0;
        cam.clearFlags=CameraClearFlags.SolidColor;cam.backgroundColor=new Color(.145f,.19f,.24f);
        cam.allowHDR=cam.allowMSAA=cam.useOcclusionCulling=false;
        cam.nearClipPlane=.01f;cam.farClipPlane=6;cam.aspect=(float)w/h;cam.fieldOfView=packets[0].fovy;
        var target=new RenderTexture(w,h,24,RenderTextureFormat.ARGB32);
        var previous=RenderTexture.active;
        var image=new Texture2D(w,h,TextureFormat.RGBA32,false);
        target.Create();cam.targetTexture=target;
        var view=new QuestImmersionView(eye.transform,eye.transform,"");
        try
        {
            void Shoot(string name,bool arm)
            {
                if(UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline==null) cam.Render();
                else UnityEngine.Rendering.RenderPipeline.SubmitRenderRequest(cam,
                    new UnityEngine.Rendering.RenderPipeline.StandardRequest{destination=target});
                RenderTexture.active=target;
                image.ReadPixels(new Rect(0,0,w,h),0,0);image.Apply();
                File.WriteAllBytes(Path.Combine(path,name+".png"),image.EncodeToPNG());
                int cyan=0, gold=0, text=0;
                foreach(var c in image.GetPixels32())
                {
                    if(c.g>120 && c.b>110 && c.g>c.r+45) cyan++;
                    if(c.r>165 && c.r>c.g+10 && c.g>110 && c.g>c.b+32) gold++;
                    if(c.r>160 && c.g>160 && c.b>160) text++;
                }
                Debug.Log($"Observer pixels {name} cyan={cyan} gold={gold} light={text}");
                Check(!arm || (cyan>300 && gold>16),"Missing arm or zone "+name);
                if (!arm) Check(text>30,"Missing text "+name);
            }
            view.Show("Practice     /     1 of 4     /     Rehearsal",
                "X   Left      A   Right      Y   Neither      B   Unsure","Right trigger to begin       /       Left trigger to pause");
            Shoot("ready",false);
            for (int i=0;i<4;i++)
            {
                var packet=packets[i];
                view.Prepare(packet,EyeFromBase(Point(packet.eye),Point(packet.look_at)));
                view.Fixate();view.Present(packet.animated?4:8);
                Shoot("condition_"+"ABCD"[i],true);
                if (packet.animated)
                {
                    for (int k=0;k<17;k++)
                    {
                        view.Present(k);
                        Shoot("scene_"+"ABCD"[i]+"_"+k.ToString("D2"),true);
                    }
                }
            }
            view.Present(-1);
            Shoot("response",false);
            view.Confidence(0,false);
            Shoot("confidence",false);
        }
        finally
        {
            view.Dispose();
            RenderTexture.active=previous;cam.targetTexture=null;
            target.Release();
            UnityEngine.Object.DestroyImmediate(image);UnityEngine.Object.DestroyImmediate(target);
            UnityEditor.SceneManagement.EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static void Check(bool ok,string reason)
    {
        if (!ok) throw new InvalidOperationException(reason);
    }
    // Local integration test for the real Player transport and JSON schema.
    // Fixed synthetic choice, one practice trial only. No device or XR session.
    private static void Loopback(string file)
    {
        var config=JsonUtility.FromJson<Config>(File.ReadAllText(file));
        config.Check();
        var server=new Uri(config.uri);
        Check(server.IsLoopback && !config.Calibrated,"Requires loopback rehearsal endpoint");
        using var link=new QuestImmersionLink();
        var timer=System.Diagnostics.Stopwatch.StartNew();
        Packet Read()
        {
            while(timer.Elapsed.TotalSeconds<20)
            {
                if (link.Take(out string json))
                {
                    var response=JsonUtility.FromJson<Packet>(json);
                    if (response!=null && response.type=="wait")
                    {
                        System.Threading.Thread.Sleep(100);
                        Send("{\"type\":\"poll\"}");
                        continue;
                    }
                    Check(response!=null && response.type=="trial","Expected practice packet, got "+response?.type+" "+response?.message);
                    response.Check();
                    return response;
                }
                Check(!link.Lost,"Loopback disconnected");
                System.Threading.Thread.Sleep(10);
            }
            throw new TimeoutException("No practice reply within 20 seconds");
        }
        void Send(string json)
        {
            Check(link.Send(json).Wait(5000) && !link.Lost,"Local send failed");
        }
        _=link.Open(server,JsonUtility.ToJson(new Request{
            type="hello",slot=config.slot,code=config.code,calibration_id=config.calibration_id,
            build="unity-editor-synthetic",pending_token=""
        }));
        var first=Read();
        Check(first.practice && first.index==1,"Requires first practice item");
        Send("{\"type\":\"poll\"}");
        var p=Read();
        Check(p.token==first.token,"Trial must persist while ready");
        Send(JsonUtility.ToJson(new Began{token=p.token}));
        const long start=10000000001L;
        var e=new Exposure(p);
        void SubmitFrame(long ns)
        {
            int k=e.Pose(ns);
            if (e.Record.head_samples.Count==0 || k!=e.Record.head_samples.Last().pose ||
                ns-e.Record.head_samples.Last().ns>=100000000L)
                e.Record.head_samples.Add(new HeadSample{ns=ns,pose=k,tracked=true,
                    position=new[]{0f,0f,0f},rotation=new[]{0f,0f,0f,1f}});
            e.Submitted(k,ns);
        }
        SubmitFrame(start);
        Send(JsonUtility.ToJson(new Presented{token=p.token,first_present_ns=e.Record.first_present_ns}));
        for(int i=10;i<p.display_ms;i+=10)
        {
            long ns=start+i*1000000L;
            SubmitFrame(ns);
        }
        e.Submitted(-1,start+p.display_ms*1000000L);
        Check(e.Choose("U",e.Record.prompt_ns+200000000L),"Synthetic answer failed");
        e.Record.timing_source="synthetic_unity_editor";
        const string testBuild="unity-editor-synthetic";
        string pendingPath=Path.Combine(Path.GetDirectoryName(file),"pending-test.json");
        var saved=new Envelope {version=ProtocolVersion,uri=config.uri,slot=config.slot,
            calibration_id=config.calibration_id,reference_id="",build=testBuild,result=e.Record};
        saved.Save(pendingPath);
        e.Record.type="choice";
        Send(JsonUtility.ToJson(e.Record));
        bool rejected=false;
        try { Envelope.Load(pendingPath,config,"different-build",""); }
        catch (InvalidDataException) { rejected=true; }
        Check(rejected,"Cross-build replay must fail");
        saved.result=Envelope.Load(pendingPath,config,testBuild,"");
        Check(saved.result.answer=="U" && saved.result.confidence==0 && saved.result.type=="result",
            "First choice did not survive restart");
        saved.result.confidence=2;
        saved.Save(pendingPath);
        Send(JsonUtility.ToJson(Envelope.Load(pendingPath,config,testBuild,"")));
        Packet next=Read();
        Check(next.practice && next.index==2 && next.token!=p.token,"Practice did not advance");
        File.Delete(pendingPath);
        Debug.Log("PASS Observer loopback v3: hello, poll, began, presented, choice, result, next token");
    }
    private static Packet Fixture()
    {
        var p=new Packet{type="trial",version=ProtocolVersion,token="fixture",panel=true,animated=true,period=1,index=1,total=12,
            fixation_ms=800,display_ms=2400,deadline_ms=2000,radius=.022f,fovy=68,
            eye=new[]{1.3f,-.10f,.64f},look_at=new[]{.5f,-.14f,.28f},
            left=new[]{.50f,-.26f,.15f},right=new[]{.50f,-.04f,.15f},points=new float[17*14*3]};
        for(int i=0;i<17;i++)
        for(int j=0;j<14;j++)
        {
            int k=3*(i*14+j);
            p.points[k]=Math.Min(8,j)*.07f;
            p.points[k+1]=-.15f+i*.005f+(j<10 ? 0 : (j%2==0 ? .048f : -.048f));
            p.points[k+2]=j<8 ? j*.05f : j==8 ? .35f : .15f;
        }
        return p;
    }
}
