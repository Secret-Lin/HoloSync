using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Trial = QuestSpatialProtocol.Trial;

/// <summary>Offline geometry and optional URP pixel checks, never starts a device session.</summary>
public static class QuestSpatialPilotViewCheck
{
    [Serializable] private sealed class Fixture { public Trial[] trials; }
    private static void Require(bool ok,string message)
    {
        if (!ok) throw new InvalidDataException("Spatial view: "+message);
    }
    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Batch only");
        try
        {
            var file=Environment.GetEnvironmentVariable("HOLOSYNC_SPATIAL_FIXTURE");
            if (!File.Exists(file)) throw new FileNotFoundException("Set HOLOSYNC_SPATIAL_FIXTURE");
            var fixture=JsonUtility.FromJson<Fixture>(File.ReadAllText(file));
            string dir=Path.Combine(Path.GetDirectoryName(Path.GetFullPath(file)),"unity_spatial");
            Check(fixture.trials,dir);
            EditorApplication.Exit(0);
        }
        catch (Exception e) {Debug.LogException(e); EditorApplication.Exit(1);}
    }

    private static void Render(Camera camera)
    {
        if (GraphicsSettings.currentRenderPipeline==null) camera.Render();
        else RenderPipeline.SubmitRenderRequest(camera,
            new RenderPipeline.StandardRequest{destination=camera.targetTexture});
    }

    private static Color32[] Capture(QuestSpatialPilotView v,Camera camera,
                                     Texture2D cpu,string dir,string key)
    {
        if (v.ReferenceCamera.enabled) Render(v.ReferenceCamera);
        Render(camera);
        RenderTexture.active=camera.targetTexture;
        cpu.ReadPixels(new Rect(0,0,cpu.width,cpu.height),0,0);
        cpu.Apply();
        File.WriteAllBytes(Path.Combine(dir,key+".png"),cpu.EncodeToPNG());
        Color32[] pixels=cpu.GetPixels32();
        int cyan=0, gold=0, violet=0;
        foreach (var c in pixels)
        {
            if (c.g>132 && c.b>100 && c.g>c.r+35) cyan++;
            if (c.r>180 && c.g>130 && c.b<130) gold++;
            if (c.r>172 && c.b>180 && c.g+30<c.r) violet++;
        }
        Require(cyan>40 && gold>20,key+" missing gripper or regions");
        Require(!key.Contains("Q2") || violet>20,key+" missing backup");
        Debug.Log($"[spatial view] {key} cyan={cyan} gold={gold} violet={violet}");
        return pixels;
    }
    private static float Difference(Color32[] a,Color32[] b)
    {
        double sum=0;
        for (int i=0;i<a.Length;i++)
            sum+=Math.Abs(a[i].r-b[i].r)+Math.Abs(a[i].g-b[i].g)+Math.Abs(a[i].b-b[i].b);
        return (float)(sum/(a.Length*3));
    }
    private static void Check(Trial[] trials,string dir)
    {
        Require(trials!=null && trials.Length>0,"Missing fixtures");
        bool immediate=trials[0].Immediate;
        string mode=immediate ? "immediate v6" : "spatial v5";
        bool pixels=SystemInfo.graphicsDeviceType!=GraphicsDeviceType.Null;
        var preview=EditorSceneManager.NewPreviewScene();
        int mask=~0;
        var auth=new HashSet<string>();
        RenderTexture saved=RenderTexture.active, target=null;
        Texture2D cpu=null;
        const int Size=1024;
        try
        {
            var head=new GameObject("Simulated centre eye");
            UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(head,preview);
            Camera camera=head.AddComponent<Camera>();
            camera.enabled=false;
            camera.cameraType=CameraType.Preview;
            camera.scene=preview;
            camera.overrideSceneCullingMask=EditorSceneManager.GetSceneCullingMask(preview);
            camera.GetUniversalAdditionalCameraData().allowXRRendering=false;
            camera.cullingMask=mask;
            camera.allowHDR=camera.allowMSAA=camera.useOcclusionCulling=false;
            camera.fieldOfView=104f; camera.aspect=1f; camera.nearClipPlane=.03f;
            var flags=camera.clearFlags;
            Color background=camera.backgroundColor;
            if (pixels)
            {
                Directory.CreateDirectory(dir);
                cpu=new Texture2D(Size,Size,TextureFormat.RGBA32,false);
                target=new RenderTexture(Size,Size,24,RenderTextureFormat.ARGB32);
                Require(target.Create(),"Missing GPU target");
                camera.targetTexture=target;
            }
            using (var v=new QuestSpatialPilotView(head.transform,immediate))
            {
                Camera mono=v.ReferenceCamera;
                mono.cameraType=CameraType.Preview;
                mono.scene=preview;
                mono.overrideSceneCullingMask=camera.overrideSceneCullingMask;
                var center=new Vector3(.32f,1.55f,-.1f);
                var heading=Quaternion.Euler(7,63,1);
                var eye=head.transform;
                foreach (var t in trials)
                {
                    t.Check(immediate ? 6 : 5);
                    bool flat=t.mode=="T3";
                    auth.Add(t.mode);
                    string key=t.mode+"_"+t.question;
                    eye.SetPositionAndRotation(center,heading);
                    v.Message("Observation only","Read the instructions\nThree held poses","Right trigger to start");
                    v.Prepare(t);
                    Require(!v.ReferenceFrame.gameObject.activeSelf && !v.MonoPlane.gameObject.activeSelf,
                        "Exposed before submission");
                    Matrix4x4 w=v.WorldFromBase;
                    Require(Mathf.Abs(w.determinant+1)<1e-4f,"Wrong handedness");
                    Require(Vector3.Distance(w.MultiplyPoint3x4(QuestImmersionProtocol.Point(t.eye)),center)<1e-5f,
                        "Invalid eye origin");
                    Vector3 look=w.MultiplyPoint3x4(QuestImmersionProtocol.Point(t.look_at))-center;
                    Require(Vector3.Dot(look.normalized,eye.forward)>.99999f,"Invalid forward axis");
                    Require(!mono.GetUniversalAdditionalCameraData().allowXRRendering &&
                        mono.targetTexture.vrUsage==VRTextureUsage.None &&
                        mono.targetTexture.dimension==TextureDimension.Tex2D,"Non-planar mono target");
                    Color32[] original=null;
                    for (int f=0;f<3;f++)
                    {
                        v.Show(f);
                        Require(v.ActivePosture==f && mono.enabled==flat &&
                            v.MonoPlane.gameObject.activeSelf==flat,"Incorrect mode");
                        Require(((camera.cullingMask&mono.cullingMask)==0)==flat,"Cross-mode leakage");
                        int visible=0;
                        foreach (var m in v.ReferenceFrame.GetComponentsInChildren<MeshFilter>())
                            if (m.name.StartsWith("Held posture"))
                            {
                                Require(m.name=="Held posture "+f,"Unrequested pose exposed");
                                visible++;
                            }
                        Require(visible==1,"Expected one held pose");
                        int shells=0;
                        foreach (var m in v.ReferenceFrame.GetComponentsInChildren<MeshFilter>())
                            if (m.name.StartsWith("Tool envelope"))
                            {
                                Require(m.name=="Tool envelope "+f,"Unrequested tool volume");
                                var a=w.MultiplyPoint3x4(QuestImmersionProtocol.Point(t.points,42*f+24));
                                var b=w.MultiplyPoint3x4(QuestImmersionProtocol.Point(t.points,42*f+27));
                                foreach (var point in m.sharedMesh.vertices)
                                {
                                    var d=m.transform.TransformPoint(point)-a;
                                    float u=Mathf.Clamp01(Vector3.Dot(d,b-a)/(b-a).sqrMagnitude);
                                    Require(Mathf.Abs((d-u*(b-a)).magnitude-.078f)<.0001f,"Tool volume size");
                                }
                                shells++;
                            }
                        Require(shells==(t.question=="Q2"?1:0),"Unexpected Q2 tool volume");
                        if (pixels)
                        {
                            var image=Capture(v,camera,cpu,dir,key+"_"+f);
                            if (f==1) original=image;
                        }
                    }
                    v.Show(1);
                    var pose=v.ReferenceFrame.localToWorldMatrix;
                    var plane=v.MonoPlane;
                    var local=eye.worldToLocalMatrix*plane.localToWorldMatrix;
                    Require(Mathf.Abs(plane.localScale.y/(2*plane.localPosition.z)-
                        Mathf.Tan(mono.fieldOfView*Mathf.Deg2Rad*.5f))<1e-5f,"Unequal angular scale");
                    Vector3 anchor=w.MultiplyPoint3x4(QuestImmersionProtocol.Point(t.points,42+27));
                    Vector3 left=center-eye.right*.032f, right=center+eye.right*.032f;
                    eye.position=left;
                    float pxL=camera.WorldToViewportPoint(anchor).x;
                    if (pixels && !flat) Capture(v,camera,cpu,dir,key+"_left");
                    eye.position=right;
                    float pxR=camera.WorldToViewportPoint(anchor).x;
                    if (pixels && !flat) Capture(v,camera,cpu,dir,key+"_right");
                    float observed=pxL-pxR;
                    float expected=.064f/(2*Vector3.Dot(eye.forward,anchor-center)*
                        Mathf.Tan(.5f*camera.fieldOfView*Mathf.Deg2Rad));
                    Require(expected>0 && Mathf.Abs(expected-observed)<.0001f,"Stereo reprojection");
                    eye.position=center+eye.right*.062f;
                    v.Show(1);
                    Require(v.ReferenceFrame.localToWorldMatrix==pose,"Moving preview frame");
                    var after=eye.worldToLocalMatrix*plane.localToWorldMatrix;
                    for (int k=0;k<16;k++) Require(Mathf.Abs(local[k]-after[k])<1e-5f,"Panel parallax");
                    float delta=-1;
                    if (pixels)
                    {
                        var moved=Capture(v,camera,cpu,dir,key+"_shift");
                        delta=Difference(original,moved);
                        Require(flat ? delta<.20f : delta>.20f,"Incorrect pixel parallax "+key+" "+delta);
                    }
                    Debug.Log($"[{mode} view] {key} mono={flat} nativeProjection64mm={observed:F5} shift62mmMAE={delta:F4}");
                    if (pixels && flat)
                    {
                        // Reproject this exact T3 item natively to catch reversed UVs,
                        // altered angular extent or a different surface material.
                        Trial twin=JsonUtility.FromJson<Trial>(JsonUtility.ToJson(t));
                        twin.mode="T2";
                        eye.SetPositionAndRotation(center,heading);
                        v.Prepare(twin);
                        v.Show(1);
                        var reference=Capture(v,camera,cpu,dir,key+"_matched_native");
                        float difference=Difference(reference,original);
                        Require(difference<3f,"Mismatched central projection "+difference);
                        Debug.Log($"[{mode} view] {key} matched T2 centre-eye MAE={difference:F4}");
                    }
                    Require(!v.Acknowledged,"Premature answer cue");
                    if (immediate)
                    {
                        v.Acknowledge();
                        v.Show(2);
                        Require(v.Acknowledged && v.ActivePosture==2,"Answer interrupted the preview");
                    }
                    v.Message("Choose","X     A     Y     B","One answer");
                    Require(!v.Acknowledged && !mono.enabled && !v.ReferenceFrame.gameObject.activeSelf &&
                        !plane.gameObject.activeSelf,"Residual stimulus in response");
                }
            }
            Require(auth.SetEquals(immediate ? new[]{"T2","T3"} : new[]{"T0","T1","T2","T3"}),"Missing display mode");
            Require(camera.cullingMask==mask && camera.clearFlags==flags &&
                camera.backgroundColor==background,"Camera not restored");
            camera.targetTexture=null;
            Debug.Log($"PASS Quest {mode} projection checks, rendered pixels="+pixels);
        }
        finally
        {
            RenderTexture.active=saved;
            if (target) { target.Release(); UnityEngine.Object.DestroyImmediate(target); }
            if (cpu) UnityEngine.Object.DestroyImmediate(cpu);
            EditorSceneManager.ClosePreviewScene(preview);
        }
    }
}
