using HoloSync;
using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEditor;
using UnityEditor.SceneManagement;

/// <summary>Offline monoscopic pixel check of the same mesh and shader used by the headset.</summary>
public static class QuestTwinPixels
{
    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Batch only");
        try
        {
            QuestStack9Check.RunTwin();
            string[] args = Environment.GetCommandLineArgs();
            Capture(args[Array.IndexOf(args,"-stackTwinPackets")+1]);
            EditorApplication.Exit(0);
        }
        catch (Exception e) { Debug.LogException(e); EditorApplication.Exit(1); }
    }

    private static void Capture(string path)
    {
        var lines = File.ReadAllLines(path);
        var snap = JsonUtility.FromJson<ColorSortSnapshot>(lines[0]);
        var state = new QuestStack9State();
        if (!state.Receive(lines[2], 0) || !state.Twin.HasDemoCube)
            throw new InvalidOperationException("Missing virtual obstacle");
        const int w=1440, h=960;
        var preview = EditorSceneManager.NewPreviewScene();
        var root = new GameObject("Offline render");
        UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(root,preview);
        var target = new RenderTexture(w,h,24,RenderTextureFormat.ARGB32);
        var old = RenderTexture.active;
        var tex = new Texture2D(w,h,TextureFormat.RGBA32,false);
        var mats = new List<Material>();
        var mesh = new QuestTwinMesh(root.transform);
        try
        {
            target.Create();
            void Box(Vector3 center, Vector3 size, Color tint)
            {
                var box=GameObject.CreatePrimitive(PrimitiveType.Cube);
                box.transform.SetParent(root.transform,false);
                box.transform.localPosition=center;
                box.transform.localScale=size;
                var material=new Material(Shader.Find("Universal Render Pipeline/Unlit"));
                mats.Add(material);
                material.SetColor("_BaseColor",tint);
                box.GetComponent<Renderer>().sharedMaterial=material;
            }
            Box(new Vector3(.5f,-.025f,.205f),new Vector3(1.05f,.046f,.87f),new Color(.12f,.165f,.206f));
            foreach(var t in snap.tracks)
            {
                var p=t.position;
                Box(new Vector3(p[0],p[1],-p[2]),Vector3.one*.0295f,
                    t.color=="red" ? new Color(.95f,.16f,.18f) : t.color=="blue" ?
                    new Color(.2f,.41f,1f) : new Color(.10f,.75f,.28f));
            }
            var eye = new GameObject("Offline viewpoint");
            eye.transform.SetParent(root.transform,false);
            var cam=eye.AddComponent<Camera>();
            cam.cameraType=CameraType.Preview; cam.scene=preview;
            cam.overrideSceneCullingMask=EditorSceneManager.GetSceneCullingMask(preview);
            cam.stereoTargetEye=StereoTargetEyeMask.None; cam.cullingMask=1<<28;
            cam.clearFlags=CameraClearFlags.SolidColor; cam.backgroundColor=new Color(.028f,.044f,.069f);
            cam.allowHDR=cam.allowMSAA=cam.useOcclusionCulling=false;
            cam.nearClipPlane=.01f; cam.farClipPlane=4; cam.aspect=(float)w/h; cam.fieldOfView=43;
            cam.targetTexture=target;
            foreach(var child in root.GetComponentsInChildren<Transform>(true)) child.gameObject.layer=28;
            mesh.Draw(state.Twin,5);
            void Shot(Vector3 where, Vector3 focus,string name)
            {
                eye.transform.position=where;
                eye.transform.LookAt(focus);
                if (GraphicsSettings.currentRenderPipeline == null) cam.Render();
                else RenderPipeline.SubmitRenderRequest(cam,new RenderPipeline.StandardRequest {destination=target});
                RenderTexture.active=target;
                tex.ReadPixels(new Rect(0,0,w,h),0,0);
                tex.Apply();
                File.WriteAllBytes(Path.Combine(Path.GetDirectoryName(path),name+".png"),tex.EncodeToPNG());
                int cyan=0, orange=0;
                foreach(var c in tex.GetPixels32())
                {
                    if(c.g>120 && c.b>110 && c.g>c.r+45) cyan++;
                    if(c.r>180 && c.g>110 && c.b<90) orange++;
                }
                if (cyan<300 || orange<12) throw new Exception($"Preview absent: cyan={cyan} orange={orange}");
                Debug.Log($"PASS {name} pixels cyan={cyan} orange={orange}");
            }
            Shot(new Vector3(-.034f,.62f,-.92f),new Vector3(.48f,.285f,.11f),"twin");
            Shot(new Vector3(.026f,.155f,-.233f),new Vector3(.19f,.081f,.019f),"contact");
            cam.targetTexture=null;
        }
        finally
        {
            RenderTexture.active=old;
            mesh.Dispose();
            target.Release();
            UnityEngine.Object.DestroyImmediate(target);
            UnityEngine.Object.DestroyImmediate(tex);
            foreach(var mat in mats) UnityEngine.Object.DestroyImmediate(mat);
            EditorSceneManager.ClosePreviewScene(preview);
        }
    }
}
