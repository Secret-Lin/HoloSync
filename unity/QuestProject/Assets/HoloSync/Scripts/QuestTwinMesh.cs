using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>One dynamic mesh for the articulated arm, soft fingers and risk glyph.</summary>
public sealed class QuestTwinMesh : IDisposable
{
    private const int Sides = 12;
    private readonly Vector3[] pose = new Vector3[QuestTwinClip.Nodes];
    private readonly List<Vector3> vertices = new List<Vector3>(4608);
    private readonly List<Vector3> normals = new List<Vector3>(4608);
    private readonly List<Color32> colors = new List<Color32>(4608);
    private readonly List<int> triangles = new List<int>(24576);
    private readonly GameObject root;
    private readonly Mesh mesh;
    private readonly Material material;
    private static readonly Color32 Shell = new Color32(43,208,253,88);
    private static readonly Color32 Collar = new Color32(176,246,255,136);
    private static readonly Color32 Palm = new Color32(95,245,209,150);
    private static readonly Color32 Contact = new Color32(255,62,34,255);
    private static readonly Color32 Caution = new Color32(255,181,31,240);
    private static readonly float[] Width = { .072f,.058f,.053f,.049f,.047f,.040f,.037f,.034f };
    private static readonly Vector2[] Ring = Circle();

    private static Vector2[] Circle()
    {
        var r = new Vector2[Sides];
        for (int i = 0; i < r.Length; i++)
        {
            float a = 2f * Mathf.PI * i / r.Length;
            r[i] = new Vector2(Mathf.Cos(a), Mathf.Sin(a));
        }
        return r;
    }

    public QuestTwinMesh(Transform owner)
    {
        var shader = Resources.Load<Shader>("QuestTwinOverlay");
        if (!shader || (!shader.isSupported && SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null))
        {
            Debug.LogWarning("[Stack9] Twin overlay shader unavailable");
            return;
        }
        root = new GameObject("Stack9 | Predicted arm only");
        root.transform.SetParent(owner, true);
        mesh = new Mesh { name = "Rizon 4 prediction" };
        mesh.MarkDynamic();
        root.AddComponent<MeshFilter>().sharedMesh = mesh;
        var renderer = root.AddComponent<MeshRenderer>();
        material = new Material(shader) { renderQueue = 3995 };
        renderer.sharedMaterial = material;
        renderer.shadowCastingMode = ShadowCastingMode.Off;
        renderer.receiveShadows = false;
        renderer.allowOcclusionWhenDynamic = false;
    }

    public void Hide() { if (root && root.activeSelf) root.SetActive(false); }
    public void Dispose()
    {
        Release(mesh);
        Release(material);
        Release(root);
    }
    private static void Release(UnityEngine.Object asset)
    {
        if (!asset) return;
#if UNITY_EDITOR
        if (!Application.isPlaying) { UnityEngine.Object.DestroyImmediate(asset); return; }
#endif
        UnityEngine.Object.Destroy(asset);
    }

    // Two bevels close the ends of each tubular link. All buffers are reused.
    private void Rod(Vector3 a, Vector3 b, float r, Color32 tint)
    {
        Vector3 n = b-a;
        float length = n.magnitude;
        if (length < .0001f) return;
        n /= length;
        Vector3 x = Vector3.Cross(n, Mathf.Abs(n.y) < .9f ? Vector3.up : Vector3.right).normalized;
        Vector3 y = Vector3.Cross(n,x);
        int start = vertices.Count;
        for (int k=0;k<4;k++)
        {
            float end = k==0 ? -1 : k==3 ? 1 : 0;
            Vector3 center = (k<2 ? a : b) + n*(r*.55f*end);
            for (int j=0;j<Sides;j++)
            {
                Vector3 radial = x*Ring[j].x + y*Ring[j].y;
                vertices.Add(center + radial*(end==0 ? r : 0));
                normals.Add(end==0 ? radial : n*end);
                colors.Add(tint);
                if (k==0) continue;
                int v=start+(k-1)*Sides+j, w=start+(k-1)*Sides+(j+1)%Sides;
                triangles.Add(v); triangles.Add(w); triangles.Add(v+Sides);
                triangles.Add(w); triangles.Add(w+Sides); triangles.Add(v+Sides);
            }
        }
    }

    private void Halo(Vector3 p, Vector3 u, Vector3 v, Color32 tint, float radius)
    {
        for (int j=0;j<Sides;j++)
        {
            var a=Ring[j]; var b=Ring[(j+1)%Sides];
            Rod(p+(u*a.x+v*a.y)*radius,p+(u*b.x+v*b.y)*radius,.0017f,tint);
        }
    }

    public void Draw(QuestTwinClip clip, double now)
    {
        if (!root) return;
        Render(clip, now, clip.Sample(now, pose), 0f);
    }

    // The isolated study renders the same links without a warning or target hint.
    // Positive panelDepth projects every vertex, not just the joints, onto the
    // same eye-relative plane. A zero depth keeps true stereo world geometry.
    public void DrawStudy(Vector3[] nodes, float panelDepth)
    {
        if (!root) throw new InvalidOperationException("Arm shader unavailable");
        root.transform.SetLocalPositionAndRotation(Vector3.zero, Quaternion.identity);
        Array.Copy(nodes, pose, pose.Length);
        Render(null, 0, 0, panelDepth);
    }

    private void Render(QuestTwinClip clip, double now, float closed, float panelDepth)
    {
        vertices.Clear(); normals.Clear(); triangles.Clear(); colors.Clear();
        for (int i=0; i<8; ++i)
        {
            var dir = (pose[i+1]-pose[i]).normalized;
            Rod(pose[i],pose[i+1],Width[i],Shell);
            Rod(pose[i]-dir*.008f,pose[i]+dir*.008f,Width[i]*1.09f,Collar);
        }
        Vector3 down = (pose[9]-pose[8]).normalized;
        Vector3 palm = pose[8]+down*.079f;
        Rod(pose[8],palm,.039f,Shell);
        Rod(palm-down*.011f,palm+down*.010f,.066f,Palm);
        for (int i=10; i<14; ++i)
        {
            Vector3 lateral = Vector3.ProjectOnPlane(pose[i]-pose[9],down).normalized;
            Vector3 basePoint = palm + lateral*.049f;
            Vector3 bend = Vector3.Lerp(basePoint,pose[i],.53f)+lateral*(.006f+.016f*closed);
            Rod(basePoint,bend,.011f,Palm);
            Rod(bend,pose[i],.009f,Palm);
        }
        if (clip != null && clip.HasDemoCube)
        {
            for (int i=0;i<8;++i)
            {
                var a=clip.Corner(i);
                for (int j=1;j<8;j*=2) if ((i & j)==0) Rod(a,clip.Corner(i|j),.0016f,Caution);
            }
        }
        if (clip != null && clip.Risk)
        {
            Color32 tint=clip.ObstacleOnly ? Caution : Contact;
            Vector3 p=clip.Hit;
            float radius=.022f+.003f*Mathf.Sin((float)(now*5));
            Halo(p,Vector3.right,Vector3.up,tint,radius);
            Halo(p,Vector3.forward,Vector3.up,tint,radius);
            Halo(p,Vector3.right,Vector3.forward,tint,radius);
            Rod(p-Vector3.up*.004f,p+Vector3.up*.004f,.005f,tint);
        }
        if (panelDepth > 0)
        {
            for (int i = 0; i < vertices.Count; i++)
            {
                Vector3 v = vertices[i];
                if (v.z <= .05f) throw new ArgumentException("Panel point behind eye");
                vertices[i] = v * (panelDepth / v.z);
            }
        }
        mesh.Clear();
        mesh.SetVertices(vertices); mesh.SetNormals(normals); mesh.SetColors(colors);
        mesh.SetTriangles(triangles,0,true);
        if (!root.activeSelf) root.SetActive(true);
    }
}
