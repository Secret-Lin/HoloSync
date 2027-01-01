using System;
using System.Collections.Generic;
using System.IO;
using HoloSync;
using UnityEngine;
using static QuestImmersionProtocol;

// Fixed-world and floating conditions use exactly the same articulated mesh.
// Only the panel projects those vertices onto a head-relative plane.
public sealed class QuestImmersionView : IDisposable
{
    private const float Depth = 1.10f;
    private readonly Transform eye, stimulus, intro, answers, fixation;
    private readonly TextMesh heading, body, footer, question;
    private readonly QuestTaskNavigation hud;
    private readonly QuestTwinMesh arm;
    private readonly Vector3[] nodes = new Vector3[14];
    private readonly Transform backdrop;
    private readonly Mesh marks;
    private readonly Material material, armMaterial;
    private readonly Texture2D reference;
    private readonly List<Vector3> vertices = new List<Vector3>();
    private readonly List<Color32> colors = new List<Color32>();
    private readonly List<int> triangles = new List<int>();
    private readonly List<Vector3> normals = new List<Vector3>();
    private Packet packet;
    private Matrix4x4 model;
    private int frame=-1, fixedVertices, fixedIndices;
    private Vector3 u, v, forward;
    private float radiansPerPixel;
    private static readonly Color32 Outline = new Color32(20,27,36,255);
    private static readonly Color32 Tip = new Color32(103,255,239,255);
    private static readonly int[] StripIndices={0,1,2,1,2,3,0,2,1,1,3,2};
    private static readonly Color Teal = new Color(.40f, .96f, .85f);
    private static readonly Color Ink = new Color(.032f, .069f, .116f);
    private static readonly Color Slate = new Color(.077f, .172f, .236f);

    public QuestImmersionView(Transform owner, Transform viewer, string imagePath)
    {
        eye=viewer;
        stimulus=Group(owner,"Observer stimulus",Vector3.zero);
        arm=new QuestTwinMesh(stimulus);
        var shader=Resources.Load<Shader>("QuestImmersionOverlay");
        if (!shader || (!shader.isSupported && SystemInfo.graphicsDeviceType!=UnityEngine.Rendering.GraphicsDeviceType.Null))
            throw new InvalidOperationException("Missing study shader");
        // Override only this view's arm. The shared twin retains its own material.
        var armRenderer=stimulus.GetComponentInChildren<MeshRenderer>(true);
        if (!armRenderer) throw new InvalidOperationException("Missing study hand mesh");
        armMaterial=new Material(shader) {renderQueue=3995};
        armMaterial.SetFloat("_Arm",1);
        armRenderer.sharedMaterial=armMaterial;
        material=new Material(shader) {renderQueue=3998};
        marks=new Mesh { name="Study reference marks" };
        stimulus.gameObject.AddComponent<MeshFilter>().sharedMesh=marks;
        stimulus.gameObject.AddComponent<MeshRenderer>().sharedMaterial=material;
        hud=QuestTaskNavigation.Create(eye);
        hud.name="Observer controls";
        backdrop=hud.Quad(stimulus,"Reference image",new Vector3(0,0,Depth),1,1,Ink);
        if (File.Exists(imagePath))
        {
            if (new FileInfo(imagePath).Length > 8388608) throw new InvalidDataException("Panel image too large");
            reference=new Texture2D(2,2,TextureFormat.RGB24,false);
            if (!reference.LoadImage(File.ReadAllBytes(imagePath),true) ||
                Math.Abs(reference.width/(float)reference.height - 16f/9) > .005f)
                throw new InvalidDataException("Invalid panel reference image");
            var props=new MaterialPropertyBlock();
            props.SetTexture("_BaseMap",reference);
            props.SetTexture("_MainTex",reference);
            props.SetColor("_BaseColor",Color.white);
            props.SetColor("_Color",Color.white);
            backdrop.GetComponent<Renderer>().SetPropertyBlock(props);
        }
        intro=Group(hud.transform,"Prompts",new Vector3(0,-.09f,1.05f));
        Card(intro,1.16f,.36f);
        heading=Line(intro,"Header",.103f,1.07f,.039f,Teal);
        body=Line(intro,"Task",.010f,1.08f,.045f,Color.white);
        footer=Line(intro,"Controls",-.094f,1.09f,.032f,new Color(.78f,.86f,.99f));
        fixation=Group(hud.transform,"Fixation",new Vector3(0,0,1.05f));
        hud.Quad(fixation,"Contrast",Vector3.zero,.055f,.055f,Ink);
        hud.Quad(fixation,"Horizontal",Vector3.back*.001f,.035f,.004f,Color.white);
        hud.Quad(fixation,"Vertical",Vector3.back*.001f,.004f,.035f,Color.white);
        // Choice UI replaces the stimulus. It never covers the movement.
        answers=Group(hud.transform,"Selection",new Vector3(0,-.05f,1.05f));
        Card(answers,1.15f,.159f);
        question=Line(answers,"Which region will any part of the open fingers enter?",.042f,1.06f,.029f,Teal);
        ColorSortPanel.Fit(question,"Which region will any part of the open fingers enter?",1.07f,.029f);
        string[] keys={"X   Left", "A   Right", "Y   Neither", "B   Unsure"};
        for (int i=0;i<keys.Length;i++)
        {
            float x=(i-1.5f)*.276f;
            hud.Quad(answers,keys[i],new Vector3(x,-.027f,-.001f),.255f,.06f,Slate);
            QuestTaskNavigation.Text(answers,"Key",new Vector3(x,-.026f,-.003f),keys[i],
                TextAnchor.MiddleCenter,.235f,.033f);
        }
        Show("HoloSync   /   Observer study","Connecting","Preview and response only");
    }

    private static Transform Group(Transform owner,string name,Vector3 local)
    {
        var tr=new GameObject(name).transform;
        tr.SetParent(owner,false);
        tr.localPosition=local;
        return tr;
    }
    private void Card(Transform group,float width,float height)
    {
        hud.Quad(group,"Background",Vector3.zero,width,height,Ink);
        hud.Quad(group,"Rule",new Vector3(0,height*.5f,-.001f),width,.005f,Teal);
    }
    private static TextMesh Line(Transform parent,string key,float y,float width,float h,Color c)
    {
        var t=QuestTaskNavigation.Text(parent,key,new Vector3(0,y,-.004f)," ",TextAnchor.MiddleCenter,width,h);
        t.color=c;
        return t;
    }
    public void Show(string title,string message,string action)
    {
        SetMode(true,false,false);
        ColorSortPanel.Fit(heading,title,1.08f,.039f);
        ColorSortPanel.Fit(body,message,1.08f,.042f);
        ColorSortPanel.Fit(footer,action,1.09f,.032f);
    }
    public void Fixate() => SetMode(false,true,false);
    public void Confidence(int value,bool keyboard)
    {
        string rating=value>0 ? "Your rating     "+value+"   /   5" : "Move left or right to select a rating";
        Show("Confidence    /    1  low     5  high", rating,
            keyboard ? "Arrow keys to select     /     A to submit     /     Enter to skip" :
            "Right stick to select     /     A to submit     /     Right trigger to skip");
    }
    private void SetMode(bool banner,bool cross,bool active)
    {
        intro.gameObject.SetActive(banner);
        fixation.gameObject.SetActive(cross);
        answers.gameObject.SetActive(false);
        if (!active) stimulus.gameObject.SetActive(false);
    }

    private Vector3 Project(Vector3 p)
    {
        p=model.MultiplyPoint3x4(p);
        if (!packet.panel) return p;
        if (p.z<.05f) throw new ArgumentException("Reference point behind eye");
        return p*(Depth/p.z);
    }

    // Two-sided strips give identical angular widths in both presentations.
    private void Strip(Vector3 a, Vector3 b, Vector3 offset, Color32 color)
    {
        int n=vertices.Count;
        vertices.Add(Project(a-offset)); vertices.Add(Project(a+offset));
        vertices.Add(Project(b-offset)); vertices.Add(Project(b+offset));
        for (int i=0;i<4;i++) { colors.Add(color); normals.Add(Vector3.back); }
        foreach (int i in StripIndices) triangles.Add(n+i);
    }
    private void Disc(Vector3 center,float radius,Color32 color)
    {
        int n=vertices.Count;
        vertices.Add(Project(center)); colors.Add(color); normals.Add(Vector3.back);
        for (int i=0; i<=24; ++i)
        {
            float angle=i*Mathf.PI/12;
            vertices.Add(Project(center+radius*(u*Mathf.Cos(angle)+v*Mathf.Sin(angle))));
            colors.Add(color); normals.Add(Vector3.back);
            if (i==0) continue;
            triangles.Add(n); triangles.Add(n+i); triangles.Add(n+i+1);
            triangles.Add(n); triangles.Add(n+i+1); triangles.Add(n+i);
        }
    }

    // Match the apparent radii in the 720-line reference image at the
    // reference viewpoint. Marker centres remain at the actual joint depths.
    private float Pixel(Vector3 center) => Vector3.Dot(center-Point(packet.eye),forward)*radiansPerPixel;
    private void Circle(Vector3 center,Vector3 u,Vector3 v,float radius,float thickness,Color32 c)
    {
        Vector3 prev=u;
        for (int k=1;k<=32;k++)
        {
            float theta=k*Mathf.PI/16;
            Vector3 d=Mathf.Cos(theta)*u+Mathf.Sin(theta)*v;
            Strip(center+prev*radius,center+d*radius,(prev+d).normalized*thickness,c);
            prev=d;
        }
    }

    public void Prepare(Packet p, Matrix4x4 worldFromBase)
    {
        packet=p;
        frame=-1;
        var referenceView=EyeFromBase(Point(p.eye), Point(p.look_at));
        model=p.panel ? referenceView : worldFromBase;
        stimulus.SetParent(p.panel ? eye : null,false);
        stimulus.SetLocalPositionAndRotation(Vector3.zero,Quaternion.identity);
        stimulus.localScale=Vector3.one;
        backdrop.gameObject.SetActive(p.panel);
        float height=Depth*2*Mathf.Tan(Mathf.Deg2Rad*p.fovy*.5f);
        backdrop.localScale=new Vector3(height*16/9,height,1);
        vertices.Clear(); colors.Clear(); triangles.Clear(); normals.Clear();
        if (p.panel && !reference)
        {
            // Rehearsal fallback. The planar grid is an illustration, not passthrough.
            var line=new Color32(91,152,178,95);
            for (int i=0;i<10;i++)
            {
                var s=new Vector3(0,(i-5)*.1f,0);
                Strip(s,s+.765f*Vector3.right,Vector3.up*.0014f,line);
            }
            for (int i=0;i<9;i++)
            {
                var s=new Vector3(i*(.765f/8),-.5f,0);
                Strip(s,s+.9f*Vector3.up,Vector3.right*.0014f,line);
            }
        }
        u=referenceView.GetRow(0);
        v=referenceView.GetRow(1);
        forward=referenceView.GetRow(2);
        radiansPerPixel=height/(Depth*720f);
        Circle(p.Node(0,9),u,v,.008f,Pixel(p.Node(0,9)),new Color32(64,150,94,255));
        Circle(p.Node(16,9),u,v,.008f,Pixel(p.Node(16,9)),new Color32(199,97,187,255));
        var zone=new Color32(255,195,74,255);
        foreach(var point in new[]{Point(p.left),Point(p.right)})
        {
            Circle(point,u,v,p.radius,2*Pixel(point),Outline);
            Circle(point,u,v,p.radius,Pixel(point),zone);
        }
        fixedVertices=vertices.Count;
        fixedIndices=triangles.Count;
        // Warm up buffers before fixation, while the display is hidden.
        Draw(packet.animated?0:8);
    }

    private void Draw(int i)
    {
        if (i==frame) return;
        for (int j=0;j<14;j++) nodes[j]=model.MultiplyPoint3x4(packet.Node(i,j));
        arm.DrawStudy(nodes,packet.panel ? Depth : 0);
        vertices.RemoveRange(fixedVertices,vertices.Count-fixedVertices);
        colors.RemoveRange(fixedVertices,colors.Count-fixedVertices);
        normals.RemoveRange(fixedVertices,normals.Count-fixedVertices);
        triangles.RemoveRange(fixedIndices,triangles.Count-fixedIndices);
        for (int j=10;j<14;j++)
        {
            var tip=packet.Node(i,j);
            Disc(tip,4*Pixel(tip),Outline);
            Disc(tip,3*Pixel(tip),Tip);
        }
        marks.Clear();
        marks.SetVertices(vertices); marks.SetColors(colors); marks.SetNormals(normals);
        marks.SetTriangles(triangles,0,true);
        frame=i;
    }
    public void Present(int index)
    {
        if (index==frame && stimulus.gameObject.activeSelf && index>=0) return;
        SetMode(false,false,index>=0);
        if (index>=0) Draw(index);
        stimulus.gameObject.SetActive(index>=0);
        answers.gameObject.SetActive(index<0);
    }

    public void Dispose()
    {
        arm.Dispose();
        foreach (UnityEngine.Object obj in new UnityEngine.Object[]{
            stimulus ? stimulus.gameObject : null, marks, material, armMaterial, reference, hud ? hud.gameObject : null})
        {
            if (!obj) continue;
            if (Application.isPlaying) UnityEngine.Object.Destroy(obj);
            else UnityEngine.Object.DestroyImmediate(obj);
        }
    }
}
