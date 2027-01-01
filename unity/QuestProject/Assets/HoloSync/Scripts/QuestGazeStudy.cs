using System;
using System.IO;
using UnityEngine;
using static QuestGazeProtocol;
#if ENABLE_INPUT_SYSTEM && UNITY_EDITOR
using UnityEngine.InputSystem;
#endif

/// <summary>Opt-in v4 observation path. Instantiated after v3 boot has disabled all task producers.</summary>
[DefaultExecutionOrder(10000)]
public sealed class QuestGazeStudy : MonoBehaviour
{
    private enum Stage { Offline, Exchange, Wait, Decode, Ready, Film, Answer, Rate, Done, Error }
    private Stage stage;
    private Config config;
    private string path,build,expected,loading;
    private QuestImmersionLink link;
    private QuestGazeView view;
    private Packet item,chunk;
    private QuestGazeFrames prior,look,alternative;
    private QuestGazeFrames Frames(string part) => part=="a" ? prior : part=="b" ? look : alternative;
    private int imageIndex,rate,lastFrame=-1;
    private bool ease,stickHeld,paused,defocused;
    private bool missingInput;
    private Playback player;
    private static bool HasInput()
    {
        if (Application.isEditor) return true;
        return OVRManager.hasInputFocus && OVRManager.hasVrFocus &&
            OVRManager.tracker!=null && OVRManager.tracker.isPositionTracked &&
            OVRInput.GetControllerOrientationTracked(OVRInput.Controller.LTouch) &&
            OVRInput.GetControllerOrientationTracked(OVRInput.Controller.RTouch);
    }
    private Result pending;
    private double next,timeout,renderDeadline;
    private static double Clock => Time.realtimeSinceStartupAsDouble;
    private static long Now => (long)(Clock*1e9);

    public void Initialize(string settings)
    {
        try
        {
            if (!QuestImmersionStudy.Requested) throw new InvalidOperationException("Study not requested");
            var rig=FindFirstObjectByType<OVRCameraRig>();
            var eye=rig && rig.centerEyeAnchor ? rig.centerEyeAnchor : Camera.main ? Camera.main.transform : null;
            if (!eye) throw new InvalidOperationException("No headset display");
            view=new QuestGazeView(eye);
            config=Config.Load(settings);
            path=Path.Combine(Path.GetDirectoryName(settings),"gaze-v4-pending.json");
            build=(Application.isEditor ? "unity-editor-" : "quest-")+Application.version;
            pending=Journal.Load(path,config,build);
            Application.onBeforeRender+=Present;
            Connect();
        }
        catch(Exception e) { Fail(e); }
    }

    private void Connect()
    {
        link=new QuestImmersionLink(MaxMessage);
        expected="next";
        stage=Stage.Exchange;
        timeout=Clock+30;
        view.Message("Stack9   /   Observation only","Connecting to workstation","Please wait");
        _=link.Open(new Uri(config.uri),config.Hello(build,Application.isEditor,pending));
    }
    private void Send(string text,string reply)
    {
        expected=reply;
        timeout=Clock+60;
        stage=Stage.Exchange;
        _=link.Send(text);
    }
    private void FreeClips()
    {
        prior?.Dispose(); prior=null;
        look?.Dispose(); look=null;
        alternative?.Dispose(); alternative=null;
        chunk=null;
    }
    private void Close()
    {
        link?.Dispose(); link=null;
        FreeClips();
        item=null;
    }
    private void Save()
    {
        Journal.Save(path,config,build,player.Record);
        pending=player.Record;
    }
    private void FinishExposure()
    {
        if (player==null) return;
        // A rating is optional. Never invalidate a completed answer while rating.
        if (stage!=Stage.Rate) player.Record.state="interrupted";
        Save();
        player=null;
    }
    private void ResetLink()
    {
        FinishExposure();
        Close();
        stage=Stage.Offline;
        next=Clock+2;
        view.Message("Connection paused","Reconnecting","An interrupted replay will not repeat");
    }
    private void Fail(Exception exception)
    {
        try { FinishExposure(); }
        catch (Exception) { Debug.LogError("[Study v4] Response journal unavailable"); }
        stage=Stage.Error;
        Close();
        view?.Message("Session stopped","Please ask the researcher for assistance","No further responses will be sent");
        Debug.LogError("[Study v4] "+exception.GetType().Name+" / "+exception.Message);
    }
    private void Result()
    {
        player=null;
        FreeClips();
        view.Message("Response recorded","Saving","Please wait");
        Send(JsonUtility.ToJson(pending),"ack");
    }
    private void Receive(string json)
    {
        var reply=JsonUtility.FromJson<Packet>(json);
        if (stage!=Stage.Exchange || reply==null) throw new InvalidDataException("Unexpected study packet");
        if (reply.type=="busy" && expected=="next")
        {
            ResetLink();
            view.Message("Waiting to reconnect","A previous connection is still open","Your saved response will be retried");
            return;
        }
        if (reply.type=="error") throw new InvalidDataException("Session unavailable");
        if (reply.type=="wait" && player==null && (expected=="next" || expected=="go"))
        {
            FreeClips();
            item=null;
            stage=Stage.Wait;
            next=Clock+1;
            view.Message("Please rest","Waiting for researcher","Your trial will wait for the right trigger");
            return;
        }
        if (expected=="ack")
        {
            if (pending==null || reply.type!="ack" || reply.token!=pending.token)
                throw new InvalidDataException("Unconfirmed response");
            File.Delete(path);
            pending=null;
            item=null;
            Send(Poll,"next");
            return;
        }
        if (expected=="next")
        {
            if (pending!=null)
            {
                if (reply.type!="resend" || reply.token!=pending.token)
                    throw new InvalidDataException("Pending response mismatch");
                Result();
                return;
            }
            if (reply.type=="complete")
            {
                stage=Stage.Done;
                Close();
                view.Message("Complete","Thank you","Please return the headset to the researcher");
                return;
            }
            reply.CheckTrial();
            item=reply;
            prior=new QuestGazeFrames(61);
            look=new QuestGazeFrames(item.look_frames);
            LoadPart("a");
            return;
        }
        reply.Match(expected,item);
        switch (expected)
        {
            case "frames":
                reply.CheckFrames(item,loading,Frames(loading).Count);
                chunk=reply;
                imageIndex=0;
                stage=Stage.Decode;
                break;
            case "go":
                player=new Playback(item);
                Begin("a");
                break;
            case "load":
                alternative=new QuestGazeFrames(61);
                LoadPart("c");
                break;
            default: throw new InvalidDataException("Unexpected study state");
        }
    }
    private void LoadPart(string part)
    {
        loading=part;
        view.Message(part=="c" ? "Request recorded" : "Stack9   /   Observation only",
            part=="c" ? "Loading the alternative" : "Preparing the next trial",
            part=="c" ? "Playback starts automatically" : "Wait for the start prompt");
        Send(item.Frames(part,0),"frames");
    }
    private void Decode()
    {
        var clip=Frames(loading);
        clip.Add(chunk.images[imageIndex++]);
        if (imageIndex<chunk.images.Length) return;
        chunk=null;
        if (!clip.Full) { Send(item.Frames(loading,clip.Count),"frames"); return; }
        if (loading=="a") LoadPart("b");
        else if (loading=="b")
        {
            missingInput=false;
            view.Ready(item);
            stage=Stage.Ready;
        }
        else Begin("c");
    }
    private void Begin(string part)
    {
        player.StartClip(part);
        stage=Stage.Film;
        renderDeadline=Clock+2;
        if (part=="b") view.Fixate();
    }
    private void Present()
    {
        if (stage!=Stage.Film || paused || defocused || lastFrame==Time.frameCount) return;
        try
        {
            if (!HasInput()) { ResetLink(); return; }
            lastFrame=Time.frameCount;
            renderDeadline=Clock+2;
            int i=player.Submit(Now);
            if (i==-2) return;
            if (i==-1)
            {
                view.Answer(player);
                stage=Stage.Answer;
                return;
            }
            if (i==0) view.ShowClip(player.Part);
            view.Picture(Frames(player.Part)[i]);
        }
        catch (Exception e) { Fail(e); }
    }
    private void Accept()
    {
        if (player.Part=="a")
        {
            Begin("b");
            prior.Dispose(); prior=null;
            return;
        }
        if (player.Part=="b" && player.Record.first=="request")
        {
            view.Message("Request recorded","Preparing a different route","Please wait");
            look.Dispose(); look=null;
            Send(item.Alternate(),"load");
            return;
        }
        Save();
        FreeClips();
        if (!item.HasRating) { Result(); return; }
        stage=Stage.Rate;
        ease=true;
        rate=0;
        stickHeld=true;
        view.Rating(ease,rate);
    }
    private void Rate(float stick,bool submit,bool skip)
    {
        if (Math.Abs(stick)<.3f) stickHeld=false;
        if (Math.Abs(stick)>.65f && !stickHeld)
        {
            stickHeld=true;
            rate=rate==0 ? 3 : Mathf.Clamp(rate+Math.Sign(stick),1,5);
            view.Rating(ease,rate);
        }
        if (!skip && !(submit && rate>0)) return;
        if (ease) player.Record.ease=skip ? 0 : rate;
        else player.Record.effort=skip ? 0 : rate;
        Save();
        if (!ease) { Result(); return; }
        ease=false;
        rate=0;
        stickHeld=true;
        view.Rating(ease,rate);
    }

    private void Update()
    {
        if (paused || defocused || stage==Stage.Done || stage==Stage.Error || config==null) return;
        try { Step(); }
        catch(Exception e) { Fail(e); }
    }
    private void Step()
    {
        if (link==null) { if (Clock>=next) Connect(); return; }
        if (link.Take(out string json)) { Receive(json); return; }
        if (link.Lost || (stage==Stage.Exchange && Clock>timeout)) { ResetLink(); return; }
        if (stage==Stage.Wait) { if (Clock>=next) Send(Poll,"next"); return; }
        if (stage==Stage.Film && Clock>renderDeadline) { ResetLink(); return; }
        if (player==null && stage!=Stage.Ready)
        {
            if (stage==Stage.Decode) Decode();
            return;
        }
        if (stage==Stage.Ready)
        {
            if (!HasInput())
            {
                if (!missingInput) view.Message("Check tracking","Wake both controllers and return to the app","The trial has not started");
                missingInput=true;
                return;
            }
            if (missingInput) { missingInput=false; view.Ready(item); return; }
        }
        else if (player!=null && !HasInput()) { ResetLink(); return; }
        bool x=false,a=false,y=false,b=false,right=false,left=false,menu=false;
        float stick=0;
        if (!Application.isEditor)
        {
            x=OVRInput.GetDown(OVRInput.RawButton.X);
            a=OVRInput.GetDown(OVRInput.RawButton.A);
            y=OVRInput.GetDown(OVRInput.RawButton.Y);
            b=OVRInput.GetDown(OVRInput.RawButton.B);
            right=OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger,OVRInput.Controller.RTouch);
            left=OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger,OVRInput.Controller.LTouch);
            menu=OVRInput.GetDown(OVRInput.Button.Start,OVRInput.Controller.LTouch);
            stick=OVRInput.Get(OVRInput.Axis2D.PrimaryThumbstick,OVRInput.Controller.RTouch).x;
        }
#if ENABLE_INPUT_SYSTEM && UNITY_EDITOR
        var k=Keyboard.current;
        if (k!=null)
        {
            x=k.xKey.wasPressedThisFrame; a=k.aKey.wasPressedThisFrame;
            y=k.yKey.wasPressedThisFrame; b=k.bKey.wasPressedThisFrame;
            right=k.spaceKey.wasPressedThisFrame; left=k.rKey.wasPressedThisFrame;
            menu=k.escapeKey.wasPressedThisFrame;
            stick=k.leftArrowKey.wasPressedThisFrame ? -1 : k.rightArrowKey.wasPressedThisFrame ? 1 : 0;
        }
#endif
        if (menu && player!=null) { ResetLink(); return; }
        if (stage==Stage.Decode) { Decode(); return; }
        if (stage==Stage.Ready) { if (right) Send(item.Begin(),"go"); return; }
        if (stage==Stage.Rate) { Rate(stick,a,right); return; }
        if (stage!=Stage.Film && stage!=Stage.Answer) return;
        long time=Now;
        if (right && player.Notice(time))
        {
            if (stage==Stage.Answer) view.Answer(player); else view.Noticed();
        }
        if (stage!=Stage.Answer) return;
        int pressed=(x?1:0)+(a?1:0)+(y?1:0)+(b?1:0)+(left?1:0);
        string choice=pressed!=1 ? "" : x ? "H1" : a ? "H2" : y ? "wait" : b ? "unsure" : "request";
        if (player.Respond(choice,time)) Accept();
    }
    private void OnApplicationPause(bool value) { paused=value; if (value) Suspend(); }
    private void OnApplicationFocus(bool value) { defocused=!value; if (!value) Suspend(); }
    private void Suspend()
    {
        if (link==null || stage==Stage.Error || stage==Stage.Done) return;
        try { ResetLink(); }
        catch(Exception e) { Fail(e); }
    }
    private void OnDestroy()
    {
        Application.onBeforeRender-=Present;
        Suspend();
        Close();
        view?.Dispose();
    }
}
