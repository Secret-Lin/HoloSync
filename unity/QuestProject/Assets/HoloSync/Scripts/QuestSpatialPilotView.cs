using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Trial = QuestSpatialProtocol.Trial;

/// <summary>
/// Observer only. Every solid is built in metres in the initial centre-eye basis.
/// T0-T2 use the native XR rig directly. T3 uses exactly the same meshes in a
/// stationary mono camera, and only a single textured quad is visible to XR.
/// </summary>
public sealed class QuestSpatialPilotView : IDisposable
{
    private const int StageLayer=29, PanelLayer=30;
    // Includes the outermost wrist capsule at 50.87 degrees in this bank.
    private const float PanelDistance=1.10f, FieldOfView=104f;
    private readonly Transform eye, stage, screen, card, acknowledgement;
    private readonly Camera mono;
    private readonly RenderTexture image;
    private readonly QuestTaskNavigation hud;
    private readonly TextMesh[] rows=new TextMesh[5];
    private readonly List<Display> displays=new List<Display>();
    private readonly Geometry fixedScene, regions, guides;
    private readonly Geometry[] arm=new Geometry[3], elbow=new Geometry[3];
    private readonly Material solid, translucent, pen, toolTint;
    private readonly Geometry[] envelope=new Geometry[3];
    private static readonly Color32 Gold=new Color32(255,218,90,255);
    private static readonly Color32 Violet=new Color32(225,163,255,255);
    private static readonly Color32 Ink=new Color32(12,23,37,255);
    private static readonly Color32[] Cube={
        new Color32(233,71,67,255),new Color32(46,202,105,255),new Color32(38,120,245,255)
    };
    // Same nominal radii as the displayed prediction's MuJoCo link capsules.
    private static readonly float[] Radius={.087f,.072f,.073f,.061f,.061f,.060f,.074f,.057f};
    private Matrix4x4 view;
    private bool flat, prepared;
    private int frame=-1;
    public Matrix4x4 WorldFromBase {get;private set;}

    // Only the study rig's cameras are touched. Layer 31 belongs to the OVR overlay.
    private sealed class Display
    {
        private readonly Camera camera;
        private readonly int mask;
        private readonly CameraClearFlags flags;
        private readonly Color background;
        public Display(Camera c)
        {
            camera=c; mask=c.cullingMask; flags=c.clearFlags; background=c.backgroundColor;
            c.clearFlags=CameraClearFlags.SolidColor;
            c.backgroundColor=Ink;
        }
        public void Show(bool native)
        {
            if (camera) camera.cullingMask=(1<<PanelLayer)|(native ? 1<<StageLayer : 0);
        }
        public void Restore()
        {
            if (!camera) return;
            camera.cullingMask=mask; camera.clearFlags=flags; camera.backgroundColor=background;
        }
    }

    public QuestSpatialPilotView(Transform eye,bool immediate=false)
    {
        this.eye=eye;
        var shader=Resources.Load<Shader>("QuestSpatialStudy");
        if (!shader || (!shader.isSupported && SystemInfo.graphicsDeviceType!=GraphicsDeviceType.Null))
            throw new InvalidOperationException("Missing spatial study shader");
        solid=new Material(shader);
        toolTint=Overlay(shader,2990,true);
        toolTint.SetFloat("_ZTest",(float)CompareFunction.LessEqual);
        translucent=Overlay(shader,3000,true);
        pen=Overlay(shader,3100,false);
        stage=new GameObject("Spatial study | reference frame").transform;
        if (stage.gameObject.scene!=eye.gameObject.scene)
            UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(stage.gameObject,eye.gameObject.scene);
        stage.gameObject.SetActive(false);
        fixedScene=new Geometry(stage,"Bench",solid);
        regions=new Geometry(stage,"Workspace cues",translucent);
        guides=new Geometry(stage,"Cue labels",pen);
        for (int i=0;i<3;++i)
        {
            arm[i]=new Geometry(stage,"Held posture "+i,solid);
            elbow[i]=new Geometry(stage,"Elbow centre "+i,pen);
            envelope[i]=new Geometry(stage,"Tool envelope "+i,toolTint);
        }

        mono=new GameObject("Spatial study | fixed mono view").AddComponent<Camera>();
        mono.enabled=false;
        mono.transform.SetParent(stage,false);
        mono.GetUniversalAdditionalCameraData().allowXRRendering=false;
        mono.cullingMask=1<<StageLayer;
        mono.depth=-100;
        mono.clearFlags=CameraClearFlags.SolidColor;
        mono.backgroundColor=Ink;
        mono.fieldOfView=FieldOfView;
        mono.aspect=1;
        mono.nearClipPlane=.03f;
        mono.farClipPlane=6f;
        mono.allowHDR=mono.allowMSAA=mono.useOcclusionCulling=false;
        image=new RenderTexture(1536,1536,24,RenderTextureFormat.ARGB32)
        {
            name="Spatial study | mono texture",
            vrUsage=VRTextureUsage.None, dimension=TextureDimension.Tex2D,
            wrapMode=TextureWrapMode.Clamp, filterMode=FilterMode.Bilinear
        };
        mono.targetTexture=image;

        hud=QuestTaskNavigation.Create(eye);
        hud.name="Spatial study | display";
        float size=2f*PanelDistance*Mathf.Tan(.5f*FieldOfView*Mathf.Deg2Rad);
        screen=hud.Quad(hud.transform,"Mono plane",Vector3.forward*PanelDistance,size,size,Color.white);
        var panel=screen.GetComponent<Renderer>();
        if (!panel.sharedMaterial.HasProperty("_BaseMap") && !panel.sharedMaterial.HasProperty("_MainTex"))
        {
            Dispose();
            throw new InvalidOperationException("Missing mono study surface texture support");
        }
        var props=new MaterialPropertyBlock();
        props.SetTexture("_BaseMap",image);
        props.SetTexture("_MainTex",image);
        panel.SetPropertyBlock(props);
        card=new GameObject("Prompts").transform;
        card.SetParent(hud.transform,false);
        card.localPosition=Vector3.forward*1.15f;
        Color mint=new Color(.40f,.95f,.83f);
        hud.Quad(card,"Card",Vector3.zero,1.55f,.62f,new Color(.05f,.12f,.18f));
        hud.Quad(card,"Rule",new Vector3(0,.31f,-.001f),1.55f,.006f,mint);
        for (int i=0;i<rows.Length;i++)
        {
            float y=i==0 ? .226f : i==4 ? -.226f : (2-i)*.091f;
            rows[i]=QuestTaskNavigation.Text(card,"Line "+i,new Vector3(0,y,-.004f)," ",
                TextAnchor.MiddleCenter,1.46f,.043f);
            rows[i].color=i==0 ? mint : i==4 ? (Color)Gold : Color.white;
        }
        if (immediate)
        {
            // Identical local status in T2 and T3, only after the decision.
            // No hint, countdown or knowledge of correctness is supplied.
            acknowledgement=new GameObject("Choice status").transform;
            acknowledgement.SetParent(hud.transform,false);
            acknowledgement.localPosition=new Vector3(0,-.44f,.8f);
            hud.Quad(acknowledgement,"Backing",Vector3.zero,.32f,.052f,Ink);
            QuestTaskNavigation.Text(acknowledgement,"Status",Vector3.back*.002f,
                "Response locked",TextAnchor.MiddleCenter,.30f,.027f);
        }
        foreach (Transform node in hud.GetComponentsInChildren<Transform>(true))
            node.gameObject.layer=PanelLayer;
        var rig=eye.GetComponentInParent<OVRCameraRig>();
        foreach (var c in (rig ? rig.transform : eye).GetComponentsInChildren<Camera>(true))
            if (c.transform==eye || (rig && (c.transform==rig.leftEyeAnchor ||
                c.transform==rig.rightEyeAnchor || c.transform==rig.centerEyeAnchor)))
                displays.Add(new Display(c));
        Hide();
    }

    private static Material Overlay(Shader shader,int queue,bool shade)
    {
        var mat=new Material(shader) {renderQueue=queue};
        mat.SetFloat("_ZWrite",0);
        mat.SetFloat("_ZTest",(float)CompareFunction.Always);
        mat.SetFloat("_Shade",shade ? 1 : 0);
        return mat;
    }
    public void Hide()
    {
        frame=-1;
        mono.enabled=false;
        stage.gameObject.SetActive(false);
        screen.gameObject.SetActive(false);
        card.gameObject.SetActive(false);
        if (acknowledgement) acknowledgement.gameObject.SetActive(false);
        foreach (var display in displays) display.Show(false);
    }
    public void Acknowledge()
    {
        if (acknowledgement && frame>=0) acknowledgement.gameObject.SetActive(true);
    }

    private void Text(int i,string value,float y,float size)
    {
        TextMesh row=rows[i];
        row.transform.localPosition=new Vector3(0,y,-.004f);
        row.characterSize=.01f;
        row.text="Ag";
        var renderer=row.GetComponent<Renderer>();
        float h=renderer.localBounds.size.y;
        if (h>0) row.characterSize*=size/h;
        row.text=value;
        float w=renderer.localBounds.size.x;
        if (w>1.45f) row.characterSize*=1.45f/w;
    }
    public void Message(string title,string body,string hint)
    {
        Hide();
        card.gameObject.SetActive(true);
        Text(0,title,.226f,.052f);
        Text(4,hint,-.226f,.040f);
        string[] lines=(body??"").Replace("\r","").Split(new[]{'\n'},3);
        for (int i=0;i<3;i++)
            Text(i+1,i<lines.Length ? lines[i] : "",(.5f*(lines.Length-1)-i)*.091f,.045f);
    }

    private Vector3 FromBase(float x,float y,float z) => view.MultiplyPoint3x4(new Vector3(x,y,z));
    private Vector3 Point(float[] a,int i) => FromBase(a[i],a[i+1],a[i+2]);
    private Vector3 Unit(int i) => view.GetColumn(i);
    public void Prepare(Trial trial)
    {
        Hide();
        prepared=false;
        view=QuestImmersionProtocol.EyeFromBase(QuestImmersionProtocol.Point(trial.eye),
            QuestImmersionProtocol.Point(trial.look_at));
        // Never parent the three-dimensional scene to a moving camera.
        stage.SetPositionAndRotation(eye.position,eye.rotation);
        WorldFromBase=stage.localToWorldMatrix*view;
        flat=trial.mode=="T3";
        if (flat && !image.IsCreated() && SystemInfo.graphicsDeviceType!=GraphicsDeviceType.Null && !image.Create())
            throw new InvalidOperationException("Cannot allocate the mono study texture");

        fixedScene.Begin();
        // Display-only reference plane inferred from the lowest resting cube.
        float table=trial.cubes[2]-.01475f;
        for (int i=6;i<trial.cubes.Length;i+=4) table=Mathf.Min(table,trial.cubes[i]-.01475f);
        Box(fixedScene,FromBase(.43f,-.04f,table-.020f),1.0f,.90f,.040f,new Color32(80,105,129,255));
        for (int i=0;i<trial.cubes.Length;i+=4)
            Brick(fixedScene,Point(trial.cubes,i),(int)trial.cubes[i+3]);
        fixedScene.End();
        DrawCues(trial);
        for (int i=0;i<3;i++) BuildPose(trial,i);
        prepared=true;
    }

    public void Show(int index)
    {
        if (!prepared || (uint)index>=3) throw new InvalidOperationException("Invalid spatial posture");
        if (index==frame) return;
        frame=index;
        card.gameObject.SetActive(false);
        foreach (var display in displays) display.Show(!flat);
        for (int i=0;i<3;i++)
        {
            arm[i].Active(i==index);
            elbow[i].Active(i==index);
            envelope[i].Active(i==index);
        }
        screen.gameObject.SetActive(flat);
        mono.enabled=flat;
        stage.gameObject.SetActive(true);
    }

    private void Box(Geometry g,Vector3 p,float x,float y,float z,Color32 c)
    {
        g.Box(p,Unit(0)*(.5f*x),Unit(1)*(.5f*y),Unit(2)*(.5f*z),c);
    }
    private void Brick(Geometry g,Vector3 p,int color) => Box(g,p,.0295f,.0295f,.0295f,Cube[color]);

    private void BuildPose(Trial trial,int index)
    {
        Vector3 Node(int i) => Point(trial.points,(14*index+i)*3);
        var body=arm[index];
        var dot=elbow[index];
        body.Begin();
        dot.Begin();
        if (trial.mode!="T0")
        {
            var shell=new Color32(67,191,238,255);
            var collar=new Color32(135,213,242,255);
            for (int i=0;i<8;i++)
            {
                // The round ends already close the joints. Superimposing a
                // second sphere at this radius produces flickering patches.
                body.Capsule(Node(i),Node(i+1),Radius[i],i==0 || i==2 || i==6 ? collar : shell);
            }
            // Place the orange dot exactly at L4, including depth. It remains visible
            // through the shell, independent of proximity to either candidate.
            if (trial.question=="Q1")
            {
                Vector3 p=Node(4);
                dot.Disc(p,.020f,Ink);
                dot.Disc(p,.014f,new Color32(255,115,41,255));
            }
        }
        var tcp=Node(9);
        // Q2 uses the existing link 8 -> 9 capsule for all four conditions.
        // Draw the boundary, never a predicted collision status or a preferred answer.
        var hull=envelope[index];
        hull.Begin();
        if (trial.question=="Q2")
            hull.Capsule(Node(8),tcp,.078f,new Color32(89,255,202,92));
        hull.End();
        var axis=(tcp-Node(8)).normalized;
        var palm=Node(8)+axis*.079f;
        var tool=new Color32(96,245,199,255);
        body.Capsule(Node(8),palm,.036f,new Color32(126,172,202,255));
        body.Cylinder(palm-axis*.012f,palm+axis*.012f,.067f,tool);
        for (int i=10;i<14;i++)
        {
            Vector3 side=Vector3.ProjectOnPlane(Node(i)-tcp,axis).normalized;
            var root=palm+.049f*side;
            var bend=Vector3.Lerp(root,Node(i),.53f)+side*.022f;
            body.Capsule(root,bend,.011f,tool);
            body.Capsule(bend,Node(i),.009f,tool);
        }
        Brick(body,tcp+axis*.016f,trial.color);
        body.End();
        dot.End();
    }

    private void DrawCues(Trial trial)
    {
        regions.Begin();
        guides.Begin();
        bool zones=trial.question=="Q1";
        Vector3 a=Point(trial.cues,zones ? 0 : 3);
        Vector3 b=Point(trial.cues,zones ? 3 : 12);
        // Labels are fixed through all three poses. The two cues and gripper
        // coordinates are identical across modes and contain no answer key.
        bool aLeft=a.x/a.z < b.x/b.z;
        Vector3 otherLabel=Vector3.zero;
        for (int i=0;i<2;i++)
        {
            Vector3 p=i==0 ? a : b;
            Color32 color=zones || i==0 ? Gold : Violet;
            var tint=color;
            tint.a=zones ? (byte)45 : (byte)82;
            if (zones)
            {
                regions.Ball(p,.08f,tint);
                guides.Ring(p,.08f,.0024f,color);
                var faint=color;
                faint.a=94;
                guides.Ring(p,.08f,.0013f,faint,true);
                guides.Ball(p,.004f,color);
            }
            else
            {
                Vector3 start=Point(trial.cues,i*9), tip=Point(trial.cues,i*9+6);
                // Nominal arm and hand silhouettes match the capsules used for scoring.
                regions.Capsule(start,p,.046f,tint);
                regions.Capsule(p,tip,.063f,tint);
                guides.Cylinder(start,p,.004f,color);
                guides.Ball(start,.009f,color);
                guides.Ball(p,.013f,color);
                var axis=(tip-p).normalized;
                var side=Vector3.Cross(axis,Unit(2)).normalized;
                if (side.sqrMagnitude<.5f) side=Vector3.Cross(axis,Unit(1)).normalized;
                Vector3 palm=Vector3.Lerp(p,tip,.57f);
                guides.Capsule(p,palm,.015f,color);
                for (int j=0;j<4;j++)
                {
                    var offset=side*((j-1.5f)*.013f);
                    guides.Capsule(palm+offset,tip+offset*1.3f-axis*(j==0 || j==3 ? .014f : 0),
                        .005f,color);
                }
                guides.Capsule(palm-axis*.015f,palm+side*.038f,.006f,color);
            }
            float outward=(i==0)==aLeft ? -1f : 1f;
            float r=zones ? .080f : .063f;
            Vector3 label=p+Vector3.right*(outward*(r+.054f*p.z));
            if (Mathf.Abs(label.x/label.z)>.89f)
                label=p+Vector3.up*((p.y>0 ? -1f : 1f)*(r+.05f*p.z));
            if (!zones) label=HandLabel(trial,p,outward,r,otherLabel);
            otherLabel=label;
            guides.Cylinder(p+(label-p).normalized*r*.9f,label,.0016f,color);
            guides.Label(label,zones ? (i==0 ? "A":"B") : (i==0 ? "H1":"H2"),color);
        }
        regions.End();
        guides.End();
    }

    // Keep H1/H2 text clear of the held object. The fallback is chosen
    // once, using the same displayed gripper samples even in T0.
    private Vector3 HandLabel(Trial trial,Vector3 p,float outward,float radius,Vector3 other)
    {
        float best=float.NegativeInfinity;
        Vector3 label=p;
        for (int j=0;j<=12;j++)
        {
            float a=((j+1)/2)*(j%2==0 ? -1 : 1)*(Mathf.PI/12);
            var candidate=p+new Vector3(outward*Mathf.Cos(a),Mathf.Sin(a),0)*(radius+.054f*p.z);
            Vector2 xy=candidate/p.z;
            float gap=.22f;
            void Avoid(Vector3 q) => gap=Mathf.Min(gap,Vector2.Distance(xy,q/q.z));
            if (other.z>0) Avoid(other);
            for (int k=0;k<6;k++) Avoid(Point(trial.cues,k*3));
            for (int f=0;f<3;f++)
                for (int k=8;k<14;k++) Avoid(Point(trial.points,f*42+k*3));
            float score=gap-.012f*Mathf.Abs(a)-
                4f*Mathf.Max(0,Mathf.Max(Mathf.Abs(xy.x),Mathf.Abs(xy.y))-.82f);
            if (score>best) {best=score; label=candidate;}
        }
        return label;
    }

    private static void Release(UnityEngine.Object o)
    {
        if (!o) return;
        if (Application.isPlaying) UnityEngine.Object.Destroy(o);
        else UnityEngine.Object.DestroyImmediate(o);
    }
    public void Dispose()
    {
        foreach (var display in displays) display.Restore();
        if (mono) {mono.enabled=false; mono.targetTexture=null;}
        if (image) image.Release();
        Release(image);
        if (stage) {stage.gameObject.SetActive(false); Release(stage.gameObject);}
        if (hud) {hud.gameObject.SetActive(false); Release(hud.gameObject);}
        Release(solid); Release(translucent); Release(pen); Release(toolTint);
        foreach (var g in envelope) g.Dispose();
        fixedScene.Dispose(); regions.Dispose(); guides.Dispose();
        foreach (var g in arm) g.Dispose();
        foreach (var g in elbow) g.Dispose();
    }

#if UNITY_EDITOR
    public Camera ReferenceCamera => mono;
    public Transform ReferenceFrame => stage;
    public Transform MonoPlane => screen;
    public int ActivePosture => frame;
    public bool Acknowledged => acknowledgement && acknowledgement.gameObject.activeSelf;
#endif

    // Build once during the preparation interval. No primitives with physics
    // components, trail history, readback, or per-frame mesh construction.
    private sealed class Geometry : IDisposable
    {
        private const int Sides=20, Steps=5;
        private readonly List<Vector3> vert=new List<Vector3>();
        private readonly List<Vector3> normals=new List<Vector3>();
        private readonly List<Color32> colors=new List<Color32>();
        private readonly List<int> tris=new List<int>();
        private readonly Mesh mesh;
        private readonly GameObject root;
        private static readonly Vector2[] UnitCircle=Circle();
        private static Vector2[] Circle()
        {
            var result=new Vector2[Sides];
            for (int i=0;i<Sides;i++)
            {
                float a=2*Mathf.PI*i/Sides;
                result[i]=new Vector2(Mathf.Cos(a),Mathf.Sin(a));
            }
            return result;
        }
        public Geometry(Transform parent,string name,Material mat)
        {
            root=new GameObject(name){layer=StageLayer};
            root.transform.SetParent(parent,false);
            mesh=new Mesh{name=name};
            root.AddComponent<MeshFilter>().sharedMesh=mesh;
            var renderer=root.AddComponent<MeshRenderer>();
            renderer.sharedMaterial=mat;
            renderer.shadowCastingMode=ShadowCastingMode.Off;
            renderer.receiveShadows=false;
            renderer.allowOcclusionWhenDynamic=false;
        }
        public void Active(bool active) => root.SetActive(active && tris.Count>0);
        public void Begin()
        {
            vert.Clear(); normals.Clear(); colors.Clear(); tris.Clear();
        }
        public void End()
        {
            mesh.Clear();
            mesh.SetVertices(vert); mesh.SetNormals(normals); mesh.SetColors(colors);
            mesh.SetTriangles(tris,0);
            Active(true);
        }
        public void Dispose() => Release(mesh);
        private void Add(Vector3 p,Vector3 n,Color32 c)
        {
            vert.Add(p); normals.Add(n); colors.Add(c);
        }
        private void Tri(int a,int b,int c) {tris.Add(a); tris.Add(b); tris.Add(c);}
        private void Face(Vector3 p,Vector3 x,Vector3 y,Vector3 normal,Color32 c)
        {
            if (Vector3.Dot(Vector3.Cross(x,y),normal)<0) x=-x;
            int k=vert.Count;
            Add(p-x-y,normal,c); Add(p+x-y,normal,c);
            Add(p+x+y,normal,c); Add(p-x+y,normal,c);
            Tri(k,k+1,k+2); Tri(k,k+2,k+3);
        }
        public void Patch(Vector3 p,float w,float h,Color32 c)
        {
            Face(p,Vector3.right*w,Vector3.up*h,Vector3.back,c);
        }
        public void Disc(Vector3 p,float r,Color32 c)
        {
            int origin=vert.Count;
            Add(p,Vector3.back,c);
            for (int i=0;i<Sides;i++)
            {
                Add(p+(Vector3)UnitCircle[i]*r,Vector3.back,c);
                Tri(origin,origin+1+(i+1)%Sides,origin+1+i);
            }
        }
        public void Box(Vector3 p,Vector3 x,Vector3 y,Vector3 z,Color32 c)
        {
            for (int sign=-1;sign<=1;sign+=2)
            {
                Face(p+x*sign,y,z,x.normalized*sign,c);
                Face(p+y*sign,z,x,y.normalized*sign,c);
                Face(p+z*sign,x,y,z.normalized*sign,c);
            }
        }
        public void Cylinder(Vector3 a,Vector3 b,float r,Color32 c) => Body(a,b,r,c,false);
        public void Capsule(Vector3 a,Vector3 b,float r,Color32 c) => Body(a,b,r,c,true);
        public void Ball(Vector3 p,float r,Color32 c) => Body(p,p,r,c,true);
        private void Body(Vector3 a,Vector3 b,float r,Color32 c,bool rounded)
        {
            var axis=(b-a).normalized;
            if (axis.sqrMagnitude<.5f) axis=Vector3.up;
            Vector3 x=Vector3.Cross(axis,Mathf.Abs(axis.y)<.9f ? Vector3.up : Vector3.right).normalized;
            Vector3 y=Vector3.Cross(axis,x);
            int n=rounded ? Steps : 1;
            for (int i=0;i<=2*n+1;i++)
            {
                float angle=(i<=n ? i-n : i-n-1)*(.5f*Mathf.PI/n);
                float cross=Mathf.Cos(angle), axial=Mathf.Sin(angle);
                var end=i<=n ? a : b;
                int k=vert.Count;
                for (int j=0;j<Sides;j++)
                {
                    Vector3 radial=x*UnitCircle[j].x+y*UnitCircle[j].y;
                    Vector3 normal=axis*axial+radial*cross;
                    Add(end+(rounded ? normal : radial*cross)*r,normal,c);
                    if (i==0) continue;
                    int l=k+j, m=k+(j+1)%Sides;
                    Tri(l-Sides,m-Sides,l); Tri(m-Sides,m,l);
                }
            }
        }
        public void Ring(Vector3 p,float radius,float r,Color32 c,bool tilted=false)
        {
            Vector3 up=tilted ? (Vector3.forward+.33f*Vector3.up).normalized : Vector3.up;
            Vector3 At(int i)=>p+radius*(Vector3.right*UnitCircle[i].x+up*UnitCircle[i].y);
            for (int j=0;j<Sides;j++) Cylinder(At(j),At((j+1)%Sides),r,c);
        }

        // Strokes in the actual cue plane are immune to font atlas and UI layer differences.
        private static readonly Dictionary<char,string> Glyph=new Dictionary<char,string>
        {
            {'A',"01110"+"10001"+"10001"+"11111"+"10001"+"10001"+"10001"},
            {'B',"11110"+"10001"+"10001"+"11110"+"10001"+"10001"+"11110"},
            {'H',"10001"+"10001"+"10001"+"11111"+"10001"+"10001"+"10001"},
            {'1',"00100"+"01100"+"00100"+"00100"+"00100"+"00100"+"01110"},
            {'2',"01110"+"10001"+"00001"+"00010"+"00100"+"01000"+"11111"}
        };
        public void Label(Vector3 p,string text,Color32 c)
        {
            float cell=.0058f*p.z;
            Patch(p,(text.Length*3f+1)*cell,4.8f*cell,Ink);
            for (int i=0;i<text.Length;i++)
            {
                string bits=Glyph[text[i]];
                for (int k=0;k<35;k++)
                    if (bits[k]=='1')
                        Patch(p+cell*new Vector3(i*6+k%5-3*text.Length+1,3-k/5,0),.52f*cell,.52f*cell,c);
            }
        }
    }
}
