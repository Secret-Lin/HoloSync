using System;
using System.IO;
using UnityEngine;
using UnityEngine.SceneManagement;
using static QuestImmersionProtocol;
#if ENABLE_INPUT_SYSTEM && UNITY_EDITOR
using UnityEngine.InputSystem;
#endif

/// <summary>
/// A file opts the entire app into an isolated display and response experiment.
/// Its absence leaves the usual Stack9 and camera paths unchanged. An invalid
/// study file is an error, never permission to fall back to a command client.
/// </summary>
[DefaultExecutionOrder(10000)]
public sealed class QuestImmersionStudy : MonoBehaviour
{
    public static bool Requested { get; private set; }
    private static string settingsPath;
    private enum Stage { Link, Wait, Ready, Fixation, Display, Confidence, Done, Error }
    private Stage stage;
    private Config config;
    private Transform eye, leftEye, rightEye;
    private QuestImmersionView view;
    private QuestImmersionLink link;
    private Packet packet;
    private Result pending;
    private Exposure exposure;
    private OVRDisplay display;
    private string pendingPath, referenceId, build;
    private string requestedToken;
    private Matrix4x4 world;
    private bool aligned, paused, appPaused, onsetSent, stickHeld, confidenceSet;
    private int pose, confidence, lastFrame=-1;
    private long fixationEnd;
    private double nextAction, responseLimit;
    private static string ReadyKey => Application.isEditor ? "Enter" : "Right trigger";
    private static string PauseKey => Application.isEditor ? "P" : "Left trigger";
    private static double Now => Time.realtimeSinceStartupAsDouble;
    private static long Ns => (long)(Now*1e9);
    private bool Running => exposure!=null;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    private static void Boot()
    {
        SceneManager.sceneLoaded-=Enter;
        settingsPath=Path.Combine(Application.persistentDataPath,"immersion.json");
        Requested=File.Exists(settingsPath);
#if UNITY_EDITOR
        string overridePath=Environment.GetEnvironmentVariable("HOLOSYNC_IMMERSION_CONFIG");
        if (!string.IsNullOrWhiteSpace(overridePath))
        {
            Requested=true;
            settingsPath=Path.GetFullPath(overridePath);
        }
#endif
        if (Requested) SceneManager.sceneLoaded+=Enter;
    }

    private static void Suppress<T>() where T:Behaviour
    {
        foreach(var c in FindObjectsByType<T>(FindObjectsInactive.Include,FindObjectsSortMode.None))
            c.enabled=false;
    }
    private static void Enter(Scene scene,LoadSceneMode mode)
    {
        if (!Requested) return;
        // Scene loaded runs before Start. Disable both network producers and UI
        // roots, even on malformed settings or a later scene reload.
        foreach(var app in FindObjectsByType<QuestSharedSpaceDemo>(FindObjectsInactive.Include,FindObjectsSortMode.None))
        {
            if (app.controlPanel) app.controlPanel.gameObject.SetActive(false);
            if (app.sceneView && app.sceneView.sharedRoot) app.sceneView.sharedRoot.gameObject.SetActive(false);
            app.gameObject.SetActive(false);
        }
        Suppress<QuestCameraBinaryTcpStreamer>();
        Suppress<QuestDepthMapProviderOpenXR>();
        Suppress<Meta.XR.PassthroughCameraAccess>();
        Suppress<Meta.XR.EnvironmentDepth.EnvironmentDepthManager>();
        if (FindFirstObjectByType<QuestImmersionStudy>()==null)
            new GameObject("HoloSync | Observer only").AddComponent<QuestImmersionStudy>();
    }

    private void Start()
    {
        if (!Requested) { enabled=false; return; }
        try
        {
            // Apply isolation before dispatching any study version. Only the
            // explicitly selected study may construct its view or socket.
            var json=File.ReadAllText(settingsPath);
            var header=JsonUtility.FromJson<QuestGazeProtocol.Header>(json);
            if (header!=null && (header.version==5 || header.version==6))
            {
                enabled=false;
                gameObject.AddComponent<QuestSpatialPilot>().Initialize(settingsPath);
                return;
            }
            if (header!=null && header.version==4)
            {
                enabled=false;
                gameObject.AddComponent<QuestGazeStudy>().Initialize(settingsPath);
                return;
            }
            var rig=FindFirstObjectByType<OVRCameraRig>();
            eye=rig && rig.centerEyeAnchor ? rig.centerEyeAnchor : Camera.main ? Camera.main.transform : null;
            leftEye=rig ? rig.leftEyeAnchor : null;
            rightEye=rig ? rig.rightEyeAnchor : null;
            if (!eye) throw new InvalidOperationException("No center eye");
            // This path belongs to the study alone. Changing the participant or
            // endpoint cannot attribute a pending response to another study.
            var directory=Path.GetDirectoryName(settingsPath);
            string panelPath=Path.Combine(directory,"immersion-panel.png");
            view=new QuestImmersionView(transform,eye,panelPath);
            build=(Application.isEditor ? "unity-editor-" : "") + Application.version;
            referenceId="";
            if (File.Exists(panelPath))
            {
                using var digest=System.Security.Cryptography.SHA256.Create();
                using var source=File.OpenRead(panelPath);
                referenceId=BitConverter.ToString(digest.ComputeHash(source)).Replace("-","").ToLowerInvariant();
            }
            config=JsonUtility.FromJson<Config>(json);
            if (config==null) throw new InvalidDataException("Invalid configuration");
            config.Check();
            if (config.Calibrated)
            {
                world=WorldMatrix(config.world_from_stimulus);
                aligned=true;
                if (!File.Exists(Path.Combine(directory,"immersion-panel.png")))
                    throw new InvalidDataException("Missing 16:9 panel reference");
            }
            pendingPath=Path.Combine(directory,"immersion-pending.json");
            pending=Envelope.Load(pendingPath,config,build,referenceId);
            Application.onBeforeRender+=BeforeRender;
            if (!Application.isEditor)
            {
                display=OVRManager.display;
                if (display!=null) display.RecenteredPose+=Recenter;
            }
            Connect();
        }
        catch (Exception ex) { Fail(ex.Message); }
    }

    private void Connect()
    {
        Close();
        requestedToken=null;
        stage=Stage.Link;
        responseLimit=Now+12;
        view.Show("Observer study","Connecting to workstation","Observation only");
        link=new QuestImmersionLink();
        string hello=JsonUtility.ToJson(new Request{
            type="hello",slot=config.slot,code=config.code,calibration_id=config.calibration_id,
            build=build,reference_id=referenceId,pending_token=pending?.token ?? ""
        });
        _=link.Open(new Uri(config.uri),hello);
    }
    private void Close()
    {
        var old=link; link=null;
        old?.Dispose();
    }
    private void Fail(string message)
    {
        stage=Stage.Error;
        Close();
        view?.Show("Session stopped",message,"Ask the researcher for assistance");
        Debug.LogWarning("[Observer] "+message);
    }
    private void Reconnect()
    {
        if (Running) Interrupt("link_loss",false);
        Close();
        stage=Stage.Link;
        nextAction=Now+2;
        view.Show("Disconnected","Reconnecting","Responses are saved locally until accepted");
    }
    private void Exchange(string json)
    {
        stage=Stage.Link;
        responseLimit=Now+10;
        _=link.Send(json);
    }

    private void Receive(string json)
    {
        Packet p=JsonUtility.FromJson<Packet>(json);
        if (p==null || stage!=Stage.Link) throw new InvalidDataException("Unexpected study packet");
        if (p.type=="error") { Fail(p.message ?? "Session unavailable"); return; }
        if (p.type=="resend")
        {
            if (pending==null || p.token!=pending.token)
                throw new InvalidDataException("Response token mismatch");
            Exchange(JsonUtility.ToJson(pending));
            return;
        }
        if (p.type=="trial") p.Check();
        else if (p.type!="wait" && p.type!="complete") throw new InvalidDataException("Unknown study packet");
        if (pending!=null)
        {
            if (p.type=="trial" && p.token==pending.token)
                throw new InvalidDataException("Repeated trial");
            File.Delete(pendingPath);
            pending=null;
        }
        bool launch=p.type=="trial" && requestedToken==p.token;
        requestedToken=null;
        packet=p;
        if (p.type=="complete")
        {
            stage=Stage.Done;
            Close();
            view.Show("Complete","Thank you","Please return the headset");
        }
        else if (p.type=="wait")
        {
            stage=Stage.Wait;
            nextAction=Now+1;
            view.Show("Please rest",p.message ?? "Waiting for researcher","The next trial waits for your trigger");
        }
        else
        {
            stage=Stage.Ready;
            if (launch && !paused) Begin(); else Ready();
        }
    }
    private void Ready()
    {
        string heading=(packet.practice ? "Practice" : "Block "+packet.period)+"     /     "+packet.index+" of "+packet.total;
        if (!config.Calibrated) heading+="     /     Rehearsal";
        if (paused) view.Show(heading,"Paused",PauseKey+" to return");
        else view.Show(heading,"X   Left      A   Right      Y   Neither      B   Unsure",
            ReadyKey+" to begin       /       "+PauseKey+" to pause");
    }

    private bool Tracked()
    {
        if (Application.isEditor) return true;
        return OVRManager.hasInputFocus && OVRManager.hasVrFocus &&
            OVRManager.tracker!=null && OVRManager.tracker.isPositionTracked &&
            OVRInput.GetControllerOrientationTracked(OVRInput.Controller.LTouch) &&
            OVRInput.GetControllerOrientationTracked(OVRInput.Controller.RTouch);
    }
    private void Begin()
    {
        if (!Tracked())
        {
            view.Show("Check tracking","Both controllers must be available","Try again when ready");
            return;
        }
        if (!aligned)
        {
            world=Matrix4x4.TRS(eye.position,eye.rotation,Vector3.one)*
                EyeFromBase(Point(packet.eye),Point(packet.look_at));
            aligned=true;
        }
        Vector3 offset=world.MultiplyPoint3x4(Point(packet.eye))-eye.position;
        Vector3 forward=world.MultiplyVector((Point(packet.look_at)-Point(packet.eye)).normalized);
        if (offset.magnitude>.10f || Vector3.Angle(forward,eye.forward)>12)
        {
            var local=eye.InverseTransformDirection(offset);
            var look=eye.InverseTransformDirection(forward);
            view.Show("Return to the reference view",
                $"Right {local.x*100:+0;-0;0}    Up {local.y*100:+0;-0;0}    Forward {local.z*100:+0;-0;0} cm",
                $"Look right {Mathf.Atan2(look.x,look.z)*Mathf.Rad2Deg:+0;-0;0} deg    Up {Mathf.Asin(Mathf.Clamp(look.y,-1,1))*Mathf.Rad2Deg:+0;-0;0} deg    /    Trigger to check");
            return;
        }
        view.Prepare(packet,world);
        exposure=new Exposure(packet);
        if (Application.isEditor) exposure.Record.timing_source="unity_editor_late_update_proxy";
        exposure.Record.world_from_stimulus=Flatten(world);
        stage=Stage.Fixation;
        onsetSent=false;
        view.Fixate();
        _=link.Send(JsonUtility.ToJson(new Began{token=packet.token}));
        fixationEnd=Ns+packet.fixation_ms*1000000L;
    }

#if UNITY_EDITOR
    // Desktop Play mode may have no running XR loader.
    private void LateUpdate() => BeforeRender();
#endif

    private void BeforeRender()
    {
        if (stage!=Stage.Display || exposure==null || exposure.Ended || lastFrame==Time.frameCount) return;
        lastFrame=Time.frameCount;
        long ns=Ns;
        var r=exposure.Record;
        if (pose>=0 && (r.head_samples.Count==0 ||
            r.head_samples[r.head_samples.Count-1].pose!=pose ||
            ns-r.head_samples[r.head_samples.Count-1].ns>=100000000L ||
            exposure.Started && exposure.ShouldHide(ns+12000000L)))
        {
            var sample=new HeadSample {
                ns=ns, pose=pose, tracked=Tracked(), position=Position(eye), rotation=Rotation(eye),
                left=Position(leftEye), right=Position(rightEye),
                left_rotation=Rotation(leftEye), right_rotation=Rotation(rightEye)
            };
            if (!sample.tracked) r.tracking_valid=false;
            if (!exposure.Started)
            {
                r.eye_position=sample.position;
                r.eye_rotation=sample.rotation;
            }
            r.head_samples.Add(sample);
        }
        exposure.Submitted(pose,ns);
    }
    private static float[] Position(Transform t)
    {
        if (!t) return Array.Empty<float>();
        var p=t.position;
        return new[]{p.x,p.y,p.z};
    }
    private static float[] Rotation(Transform t)
    {
        if (!t) return Array.Empty<float>();
        var q=t.rotation;
        return new[]{q.x,q.y,q.z,q.w};
    }

    private void Confidence()
    {
        view.Confidence(confidenceSet ? confidence : 0,Application.isEditor);
    }
    private void Save(Result r)
    {
        new Envelope{version=ProtocolVersion,uri=config.uri,slot=config.slot,
            calibration_id=config.calibration_id,reference_id=referenceId,build=build,result=r}.Save(pendingPath);
    }
    private void LockFirstAnswer()
    {
        // Persist a complete, confidence-missing result first. A restart can
        // retransmit it through the same result token even if choice was lost.
        Result record=exposure.Record;
        Save(record);
        record.type="choice";
        string json=JsonUtility.ToJson(record);
        record.type="result";
        _=link.Send(json);
        stage=Stage.Confidence; confidence=3; confidenceSet=false; stickHeld=true;
        Confidence();
    }
    private void Submit(bool transmit)
    {
        pending=exposure.Record;
        Save(pending);
        exposure=null;
        if (transmit)
        {
            view.Show("Response stored","Saving","Please wait");
            Exchange(JsonUtility.ToJson(pending));
        }
    }
    private void Interrupt(string why,bool transmit)
    {
        if (!Running) return;
        var record=exposure.Record;
        record.interruption=why;
        // Losing the connection or skipping optional confidence after a
        // complete trial cannot change the first answer or its validity.
        if (!exposure.Answered)
        {
            if (record.invalid_reason=="") record.invalid_reason=why;
            if (why=="tracking_lost" || why=="recenter") record.tracking_valid=false;
        }
        if (exposure.Started && !exposure.Ended && why!="user_pause") record.display_end_ns=Ns;
        record.confidence=0;
        Submit(transmit);
    }
    private void Recenter()
    {
        if (stage==Stage.Error || stage==Stage.Done) return;
        try
        {
            aligned=false;
            if (Running) Interrupt("recenter",!config.Calibrated);
            if (config.Calibrated) Fail("Recentered. Recheck calibration");
        }
        catch (Exception ex) { Fail(ex.Message); }
    }
    private void OnApplicationPause(bool value)
    {
        appPaused=value;
        if (!value || stage==Stage.Error || stage==Stage.Done || view==null) return;
        try
        {
            if (Running) Interrupt("headset_pause",false);
            paused=true;
            Close();
            stage=Stage.Link;
            nextAction=Now+1;
        }
        catch (Exception ex) { Fail(ex.Message); }
    }
    private void OnDestroy()
    {
        Application.onBeforeRender-=BeforeRender;
        if (display!=null) display.RecenteredPose-=Recenter;
        Close();
        view?.Dispose();
    }

    private void Update()
    {
        if (appPaused || stage==Stage.Done || stage==Stage.Error) return;
        try { Step(); }
        catch (Exception ex) { Fail(ex.Message); }
    }

    private void Step()
    {
        if (link==null) { if (Now>=nextAction) Connect(); return; }
        if (link.Take(out string json)) { Receive(json); return; }
        if (link.Lost || (stage==Stage.Link && Now>responseLimit)) { Reconnect(); return; }
        if (stage==Stage.Link) return;
        if (stage==Stage.Wait)
        {
            if (Now>=nextAction) Exchange("{\"type\":\"poll\"}");
            return;
        }
        bool pause=false, start=false, x=false, a=false, y=false, b=false, held=false;
        float stick=0;
        if (!Application.isEditor)
        {
            pause=OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger,OVRInput.Controller.LTouch);
            start=OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger,OVRInput.Controller.RTouch);
            x=OVRInput.GetDown(OVRInput.RawButton.X);
            a=OVRInput.GetDown(OVRInput.RawButton.A);
            y=OVRInput.GetDown(OVRInput.RawButton.Y);
            b=OVRInput.GetDown(OVRInput.RawButton.B);
            held=OVRInput.Get(OVRInput.RawButton.X) || OVRInput.Get(OVRInput.RawButton.A) ||
                 OVRInput.Get(OVRInput.RawButton.Y) || OVRInput.Get(OVRInput.RawButton.B);
            stick=OVRInput.Get(OVRInput.Axis2D.PrimaryThumbstick,OVRInput.Controller.RTouch).x;
        }
#if ENABLE_INPUT_SYSTEM && UNITY_EDITOR
        var k=Keyboard.current;
        if (k!=null)
        {
            pause=k.pKey.wasPressedThisFrame;
            start=k.enterKey.wasPressedThisFrame;
            x=k.xKey.wasPressedThisFrame; a=k.aKey.wasPressedThisFrame;
            y=k.yKey.wasPressedThisFrame; b=k.bKey.wasPressedThisFrame;
            held=k.xKey.isPressed || k.aKey.isPressed || k.yKey.isPressed || k.bKey.isPressed;
            stick=k.leftArrowKey.wasPressedThisFrame ? -1 : k.rightArrowKey.wasPressedThisFrame ? 1 : 0;
        }
#endif
        if (Running && exposure.Started && !onsetSent)
        {
            onsetSent=true;
            _=link.Send(JsonUtility.ToJson(new Presented{token=packet.token,
                first_present_ns=exposure.Record.first_present_ns}));
        }
        if (Running && (!Tracked() || !exposure.Record.tracking_valid))
        {
            paused=true; Interrupt("tracking_lost",true); return;
        }
        if (pause)
        {
            if (Running) { paused=true; Interrupt("user_pause",true); }
            else { paused=!paused; Ready(); }
            return;
        }
        if (stage==Stage.Ready)
        {
            // A researcher may have paused or withdrawn the session while the
            // participant read the instructions. Confirm before fixation.
            if (!paused && start)
            {
                requestedToken=packet.token;
                Exchange("{\"type\":\"poll\"}");
            }
            return;
        }
        long ns=Ns;
        if ((stage==Stage.Fixation || stage==Stage.Display) &&
            exposure.Buttons(x,a,y,b,held,ns))
        {
            LockFirstAnswer();
            return;
        }
        if (stage==Stage.Fixation)
        {
            if (ns<fixationEnd) return;
            stage=Stage.Display;
            pose=exposure.Pose(ns);
            view.Present(pose);
            return;
        }
        if (stage==Stage.Display)
        {
            if (!exposure.Started)
            {
                if (ns-fixationEnd>1000000000L) Interrupt("no_render_event",true);
                return;
            }
            if (exposure.Ended)
            {
                if (exposure.Record.invalid_reason!="" || exposure.Concluded(ns)) Submit(true);
                return;
            }
            if (ns-exposure.Record.first_present_ns>(packet.display_ms+1000)*1000000L)
            {
                Interrupt("no_prompt_render_event",true);
                return;
            }
            pose=exposure.ShouldHide(ns) ? -1 : exposure.Pose(ns);
            view.Present(pose);
            return;
        }
        if (stage==Stage.Confidence)
        {
            if (Mathf.Abs(stick)<.3f) stickHeld=false;
            else if (Mathf.Abs(stick)>.65f && !stickHeld)
            {
                stickHeld=confidenceSet=true;
                confidence=Mathf.Clamp(confidence+Math.Sign(stick),1,5);
                Confidence();
            }
            if (start || (a && confidenceSet))
            {
                exposure.Record.confidence=start ? 0 : confidence;
                Submit(true);
            }
        }
    }

}
