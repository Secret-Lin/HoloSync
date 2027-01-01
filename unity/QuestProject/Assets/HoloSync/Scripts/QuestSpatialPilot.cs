using System;
using System.IO;
using UnityEngine;
using static QuestSpatialProtocol;
#if ENABLE_INPUT_SYSTEM && UNITY_EDITOR
using UnityEngine.InputSystem;
#endif

/// <summary>Isolated spatial pilot. The workstation alone keeps keys and scores.</summary>
[DefaultExecutionOrder(10000)]
public sealed class QuestSpatialPilot : MonoBehaviour
{
    private enum Stage { Offline, Next, Wait, Ready, Go, Display, Answer, Rate, Ack, Feedback, Done, Error }
    private Stage stage;
    private Config config;
    private Trial trial;
    private Exposure exposure;
    private Result pending;
    private string path,build;
    private QuestImmersionLink link;
    private QuestSpatialPilotView view;
    private Transform eye,left,right;
    private Camera headset;
    private OVRDisplay display;
    private bool paused,defocused,missingInput,ease,stickHeld;
    private double timeout,next;
    private int lastFrame=-1,rating;
    private static double Clock => Time.realtimeSinceStartupAsDouble;
    private long Ns
    {
        get
        {
#if UNITY_EDITOR
            if (auto) return syntheticNs;
#endif
            return (long)(Clock*1e9);
        }
    }
#if UNITY_EDITOR
    // This is a process-local reference only. The batch runner owns the
    // process and exits after its empty-scene check. Never write XR assets.
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void IsolateBatchRun()
    {
        if (!Application.isBatchMode || Environment.GetEnvironmentVariable("HOLOSYNC_SPATIAL_AUTO")!="1" ||
            UnityEditor.SessionState.GetString("HoloSync.SpatialPilotCheck.Started","")=="") return;
        UnityEngine.XR.Management.XRGeneralSettings.Instance=null;
        Debug.Log("[Spatial] Offline check, XR autostart disabled in memory");
    }

    private bool auto,retried;
    private long syntheticNs=100000000000L;
    public bool Complete => stage==Stage.Done;
    public bool Error => stage==Stage.Error;
    public bool Immediate => config!=null && config.version==6;
    public int Acknowledged { get; private set; }
    public bool Retried => retried;
    public int Submitted { get; private set; }
    private void EditorEyes()
    {
        if (auto || !eye)
        {
            eye=new GameObject("Pilot simulated head").transform;
            eye.SetParent(transform,false);
            eye.position=new Vector3(0,1.6f,0);
        }
        if (auto || !left || !right || (left.position-right.position).sqrMagnitude<.001f)
        {
            left=new GameObject("Synthetic eye L").transform;
            left.SetParent(eye,false);
            left.localPosition=Vector3.left*.032f;
            right=new GameObject("Synthetic eye R").transform;
            right.SetParent(eye,false);
            right.localPosition=Vector3.right*.032f;
        }
    }
    // Editor batch mode has no active XR display. Exercise identical timing
    // and response code with an explicitly synthetic head and display clock.
    private void LateUpdate()
    {
        if (auto && exposure!=null)
        {
            syntheticNs+=11111112L;
            eye.position=new Vector3(.025f*Mathf.Sin((float)((syntheticNs%5000000000L)*1.2566370614e-9)),1.6f,0);
        }
        Present();
    }
#endif

    public void Initialize(string settingsPath)
    {
        try
        {
            if (!QuestImmersionStudy.Requested) throw new InvalidOperationException("Study not requested");
            config=Config.Load(settingsPath);
            var rig=FindFirstObjectByType<OVRCameraRig>();
            eye=rig && rig.centerEyeAnchor ? rig.centerEyeAnchor : Camera.main ? Camera.main.transform : null;
            left=rig ? rig.leftEyeAnchor : null;
            right=rig ? rig.rightEyeAnchor : null;
#if UNITY_EDITOR
            auto=Application.isBatchMode && Environment.GetEnvironmentVariable("HOLOSYNC_SPATIAL_AUTO")=="1";
            if (auto && !new Uri(config.uri).IsLoopback)
                throw new InvalidOperationException("Synthetic batch mode requires loopback");
            EditorEyes();
#endif
            if (!eye || !left || !right) throw new InvalidOperationException("Missing stereo rig");
            headset=eye.GetComponent<Camera>();
            view=new QuestSpatialPilotView(eye,config.version==6);
            path=Path.Combine(Path.GetDirectoryName(settingsPath),config.PendingName);
            build=(Application.isEditor ? "unity-editor-" : "quest-")+Application.version;
            pending=Journal.Load(path,config,build);
            Application.onBeforeRender+=Present;
            if (!Application.isEditor)
            {
                display=OVRManager.display;
                if (display!=null) display.RecenteredPose+=Recenter;
            }
            Connect();
        }
        catch (Exception e) { Fail(e); }
    }
    private bool Tracked()
    {
        if (Application.isEditor) return true;
        if (!eye || !left || !right || !headset || !headset.stereoEnabled) return false;
        float ipd=Vector3.Distance(left.position,right.position);
        return ipd>.025f && ipd<.095f && OVRManager.hasVrFocus && OVRManager.hasInputFocus &&
            OVRManager.tracker!=null && OVRManager.tracker.isPositionTracked &&
            OVRInput.GetControllerOrientationTracked(OVRInput.Controller.LTouch) &&
            OVRInput.GetControllerOrientationTracked(OVRInput.Controller.RTouch);
    }
    private void Connect()
    {
        link=new QuestImmersionLink();
        stage=Stage.Next;
        timeout=Clock+30;
        view.Message("Observation only","Connecting to the study","Please wait");
        _=link.Open(new Uri(config.uri),config.Hello(build,pending));
    }
    private void Send(string text,Stage expected)
    {
        timeout=Clock+30;
        stage=expected;
        _=link.Send(text);
    }
    private void Close()
    {
        var old=link;
        link=null;
        old?.Dispose();
    }
    private void Save()
    {
        Journal.Save(path,config,build,exposure.Record);
        pending=exposure.Record;
    }
    private void ResetLink(bool lostTracking=false)
    {
        if (exposure!=null)
        {
            // An answer already locked remains valid if a rating is interrupted.
            if (lostTracking && exposure.Record.state!="ok") exposure.Record.tracked=false;
            Save();
            exposure=null;
        }
        Close();
        trial=null;
        stage=Stage.Offline;
        next=Clock+1;
        view.Message("Observation paused","Reconnecting","Any saved response will be resent");
    }
    private void Fail(Exception e)
    {
        try { if (exposure!=null) Save(); }
        catch (Exception) { Debug.LogError("[Spatial] Could not update response journal"); }
        stage=Stage.Error;
        Close();
        view?.Message("Study stopped","Please ask the researcher for help","No further responses will be sent");
        Debug.LogError("[Spatial] "+e.GetType().Name+" / "+e.Message);
    }
    private void SendResult()
    {
        exposure=null;
        view.Message("Response recorded","Saving","Please wait");
        Send(JsonUtility.ToJson(pending),Stage.Ack);
    }

    private void Receive(string json)
    {
        var p=JsonUtility.FromJson<Reply>(json);
        if (p==null || p.type=="error") throw new InvalidDataException("Study service rejected request");
        if (stage==Stage.Next && p.type=="busy") { ResetLink(); return; }
        if (stage==Stage.Ack)
        {
            if (p.type!="ack" || pending==null || p.token!=pending.token)
                throw new InvalidDataException("Unconfirmed response");
            File.Delete(path);
            pending=null;
            trial=null;
#if UNITY_EDITOR
            Acknowledged++;
            if (auto) Debug.Log("[Spatial v"+config.version+"] Synthetic ACK "+Acknowledged);
#endif
            if (p.complete) { Finish(); return; }
            if (!string.IsNullOrWhiteSpace(p.feedback))
            {
                view.Message("Practice feedback",p.feedback,"Next question will wait for your trigger");
                stage=Stage.Feedback;
                next=Clock+4;
#if UNITY_EDITOR
                if (auto) next=Clock;
#endif
            }
            else Send(Poll,Stage.Next);
            return;
        }
        if (stage==Stage.Next && pending!=null)
        {
            if (p.type!="resend" || p.token!=pending.token)
                throw new InvalidDataException("Pending response mismatch");
            SendResult();
            return;
        }
        if ((stage==Stage.Next || stage==Stage.Go) && p.type=="wait")
        {
            trial=null;
            stage=Stage.Wait;
            next=Clock+1;
            view.Message("Please rest",p.message ?? "Waiting for researcher","Next trial waits for your trigger");
            return;
        }
        if ((stage==Stage.Next || stage==Stage.Go) && p.type=="complete") { Finish(); return; }
        if (stage==Stage.Go)
        {
            if (p.type!="go" || p.token!=trial.token) throw new InvalidDataException("Invalid start response");
            view.Prepare(trial);
            exposure=new Exposure(trial,view.WorldFromBase,config.version);
            Save();
            stage=Stage.Display;
            timeout=Clock+2;
            if (!Tracked()) ResetLink(true);
            return;
        }
        if (stage!=Stage.Next) throw new InvalidDataException("Unexpected response");
        trial=JsonUtility.FromJson<Trial>(json);
        trial.Check(config.version);
        stage=Stage.Ready;
        missingInput=false;
        Ready();
    }
    private void Finish()
    {
        stage=Stage.Done;
        Close();
        view.Message("Complete","Thank you","Please return the headset");
    }
    private void Ready()
    {
        string label=trial.practice ? "Practice   "+trial.index+" / 4" :
            "Block "+trial.block+"   /   "+((trial.index-5)%trial.BlockSize+1)+" of "+trial.BlockSize;
        if (trial.question=="Q1")
            view.Message(label+"   /   Elbow",
                "In the three poses, which sphere first\ncontains the elbow center (L4)?\nX  Sphere A    A  Sphere B    Y  Neither    B  Unsure",
                trial.Immediate ? "Right trigger to start. Answer during the preview (3.6 s). First press is final." :
                    "Right trigger to start. Answer after all poses.");
        else
            view.Message(label+"   /   Reach",
                "Keep 1 cm clear of the robot and green shell.\nCheck all poses. Prefer gold H1, then violet H2.\nX  H1       A  H2       Y  Wait       B  Unsure",
                "Right trigger to start. Answer after all poses.");
    }
    private void Present()
    {
        if (paused || defocused || stage!=Stage.Display || lastFrame==Time.frameCount) return;
        try
        {
            if (!Tracked()) { ResetLink(true); return; }
            lastFrame=Time.frameCount;
            timeout=Clock+2;
            int frame=exposure.Submit(Ns,eye,left,right);
            if (frame<0) return;
            if (frame<3)
            {
                view.Show(frame);
#if UNITY_EDITOR
                Submitted++;
#endif
                return;
            }
            view.Hide();
            if (trial.Immediate) { CompleteExposure(); return; }
            if (trial.question=="Q1")
                view.Message("Which sphere first contained the elbow?",
                    "X   Sphere A          A   Sphere B\nY   Neither             B   Unsure","Choose one answer");
            else
                view.Message("Which reach would you choose?",
                    "X   H1                    A   H2\nY   Wait                 B   Unsure","Choose one answer");
            stage=Stage.Answer;
        }
        catch (Exception e) { Fail(e); }
    }
    private void Rating()
    {
        string value=rating==0 ? "Select a rating" : rating+" / 5";
        view.Message(ease ? "How easy was it to understand the motion?" : "How much mental effort did it take?",
            (ease ? "1  Very hard                     5  Very easy" :
                "1  Very low                      5  Very high")+"\n"+value,
            "Right stick to adjust    A to save    Trigger to skip");
    }
    private void Rate(float stick,bool submit,bool skip)
    {
        if (Math.Abs(stick)<.3f) stickHeld=false;
        if (Math.Abs(stick)>.65f && !stickHeld)
        {
            stickHeld=true;
            rating=rating==0 ? 3 : Mathf.Clamp(rating+Math.Sign(stick),1,5);
            Rating();
        }
        if (!skip && (!submit || rating==0)) return;
        if (ease) exposure.Record.ease=skip ? 0 : rating;
        else exposure.Record.effort=skip ? 0 : rating;
        Save();
        if (!ease) { SendResult(); return; }
        ease=false;
        rating=0;
        stickHeld=true;
        Rating();
    }
    private void Update()
    {
        if (paused || defocused || config==null || stage==Stage.Done || stage==Stage.Error) return;
        try { Step(); }
        catch (Exception e) { Fail(e); }
    }
    private void Step()
    {
        if (link==null) { if (Clock>=next) Connect(); return; }
        if (link.Take(out string json)) { Receive(json); return; }
        if (link.Lost) { ResetLink(); return; }
        if (stage==Stage.Next || stage==Stage.Go || stage==Stage.Ack)
        {
            if (Clock>timeout) ResetLink();
            return;
        }
        if (stage==Stage.Wait || stage==Stage.Feedback)
        {
            if (Clock>=next) Send(Poll,Stage.Next);
            return;
        }
        if (stage==Stage.Ready)
        {
            if (!Tracked())
            {
                if (!missingInput) view.Message("Check tracking","Wake both controllers and check the headset",
                    "The trial has not started");
                missingInput=true;
                return;
            }
            if (missingInput) { missingInput=false; Ready(); return; }
        }
        else if (!Tracked()) { ResetLink(true); return; }
        if (stage==Stage.Display && Clock>timeout) { ResetLink(); return; }
        bool x=false,a=false,y=false,b=false,trigger=false;
        float stick=0;
        if (!Application.isEditor)
        {
            x=OVRInput.GetDown(OVRInput.RawButton.X);
            a=OVRInput.GetDown(OVRInput.RawButton.A);
            y=OVRInput.GetDown(OVRInput.RawButton.Y);
            b=OVRInput.GetDown(OVRInput.RawButton.B);
            trigger=OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger,OVRInput.Controller.RTouch);
            stick=OVRInput.Get(OVRInput.Axis2D.PrimaryThumbstick,OVRInput.Controller.RTouch).x;
        }
#if ENABLE_INPUT_SYSTEM && UNITY_EDITOR
        var key=Keyboard.current;
        if (key!=null)
        {
            x=key.xKey.wasPressedThisFrame; a=key.aKey.wasPressedThisFrame;
            y=key.yKey.wasPressedThisFrame; b=key.bKey.wasPressedThisFrame;
            trigger=key.spaceKey.wasPressedThisFrame;
            stick=key.leftArrowKey.wasPressedThisFrame ? -1 : key.rightArrowKey.wasPressedThisFrame ? 1 : 0;
        }
#endif
#if UNITY_EDITOR
        if (auto)
        {
            trigger=stage==Stage.Ready;
            // v6 exercises each of the three pose intervals, including one
            // deliberate timeout. The fixed script has no access to scores.
            bool pressDuring=stage==Stage.Display && trial.Immediate && trial.index!=9 &&
                exposure.Record.onsets_ns[0]!=0 &&
                Ns-exposure.Record.onsets_ns[0]>=((trial.index-1)%3==0 ? 500 :
                    (trial.index-1)%3==1 ? 1600 : 2800)*Ms;
            if (pressDuring || (stage==Stage.Answer && Ns-exposure.Record.prompt_ns>=500*Ms))
            {
                int i=(trial.index-1)%4;
                x=i==0; a=i==1; y=i==2; b=i==3;
            }
            if (stage==Stage.Rate)
            {
                a=rating==(ease ? 4 : 2);
                stick=stickHeld ? 0 : ease ? 1 : -1;
            }
        }
#endif
        if (stage==Stage.Ready) { if (trigger) Send(trial.Begin(),Stage.Go); return; }
        if (stage==Stage.Rate) { Rate(stick,a,trigger); return; }
        if (!exposure.Respond(Ns,x,a,y,b)) return;
        if (trial.Immediate)
        {
            // Remain in Display until the last pose ends, even after an
            // early choice. Only prebuilt visual feedback runs in this window.
            if (exposure.Record.answer!="timeout") view.Acknowledge();
            return;
        }
        CompleteExposure();
    }
    private void CompleteExposure()
    {
        Save();
#if UNITY_EDITOR
        if (auto && !retried && trial.index==1)
        {
            retried=true;
            ResetLink();
            // Simulate power loss between flushing and publishing the response.
            File.Move(path,path+".tmp");
            pending=Journal.Load(path,config,build);
            if (!File.Exists(path) || File.Exists(path+".tmp") || pending==null || pending.state!="ok")
                throw new InvalidDataException("Could not recover staged response");
            return;
        }
#endif
        if (!trial.HasRating) { SendResult(); return; }
        stage=Stage.Rate;
        ease=true;
        rating=0;
        stickHeld=true;
        Rating();
    }

    private void Recenter() => Suspend(true);
    private void OnApplicationPause(bool value) { paused=value; if (value) Suspend(true); }
    private void OnApplicationFocus(bool value)
    {
#if UNITY_EDITOR
        // A batch Editor has no foreground window.
        if (Application.isBatchMode) return;
#endif
        defocused=!value;
        if (!value) Suspend(true);
    }
    private void Suspend(bool lostTracking)
    {
        if (link==null || stage==Stage.Done || stage==Stage.Error) return;
        try { ResetLink(lostTracking); }
        catch (Exception e) { Fail(e); }
    }
    private void OnDestroy()
    {
        Application.onBeforeRender-=Present;
        if (display!=null) display.RecenteredPose-=Recenter;
        if (exposure!=null && stage!=Stage.Error)
        {
            try { Save(); }
            catch (Exception e) { Debug.LogError("[Spatial] "+e.GetType().Name); }
        }
        Close();
        view?.Dispose();
    }
}
