using System;
using System.IO;
using HoloSync;
using UnityEngine;
using static QuestGazeProtocol;

/// <summary>Only current trial assets, uploaded once, with no readable texture copies.</summary>
public sealed class QuestGazeFrames : IDisposable
{
    private readonly Texture2D[] frames;
    public int Count {get;private set;}
    public bool Full => Count==frames.Length;
    public Texture2D this[int i] => frames[i];
    public QuestGazeFrames(int length) { frames=new Texture2D[length]; }
    public void Add(string encoded)
    {
        if (Full || string.IsNullOrEmpty(encoded) || encoded.Length>2100000)
            throw new InvalidDataException("Invalid picture size");
        byte[] raw=Convert.FromBase64String(encoded);
        if (raw.Length<33 || raw[0]!=137 || raw[1]!=80 || raw[2]!=78 || raw[3]!=71 ||
            raw[4]!=13 || raw[5]!=10 || raw[6]!=26 || raw[7]!=10 ||
            raw[12]!=73 || raw[13]!=72 || raw[14]!=68 || raw[15]!=82 ||
            raw[16]!=0 || raw[17]!=0 || raw[18]!=2 || raw[19]!=128 ||
            raw[20]!=0 || raw[21]!=0 || raw[22]!=2 || raw[23]!=172 ||
            raw[24]!=8 || raw[25]!=2)
            throw new InvalidDataException("Expected a 640 x 684 RGB frame");
        var frame=new Texture2D(2,2,TextureFormat.RGB24,false,false);
        try
        {
            if (!frame.LoadImage(raw,true) || frame.width!=640 || frame.height!=684)
                throw new InvalidDataException("Frame decode failed");
            frame.wrapMode=TextureWrapMode.Clamp;
            frame.filterMode=FilterMode.Bilinear;
            frames[Count++]=frame;
        }
        catch { Release(frame); throw; }
    }
    private static void Release(Texture2D t)
    {
        if (Application.isPlaying) UnityEngine.Object.Destroy(t);
        else UnityEngine.Object.DestroyImmediate(t);
    }
    public void Dispose()
    {
        for(int i=0;i<Count;i++) Release(frames[i]);
        Count=0;
    }
}

/// <summary>Head-relative, fixed first-person replay. The image never follows eye gaze.</summary>
public sealed class QuestGazeView : IDisposable
{
    private readonly QuestTaskNavigation hud;
    private readonly Transform surface, card, film, cross;
    private readonly Renderer screen;
    private readonly MaterialPropertyBlock props=new MaterialPropertyBlock();
    private readonly TextMesh[] lines=new TextMesh[8];
    private readonly TextMesh status;
    private readonly Color mint=new Color(.38f,.95f,.84f), light=new Color(.83f,.91f,.97f);
    private readonly Color gold=new Color(1,.82f,.39f);
    public QuestGazeView(Transform viewer)
    {
        hud=QuestTaskNavigation.Create(viewer);
        hud.name="Stack9 | Fixed view study";
        surface=hud.transform;
        surface.localPosition=new Vector3(0,0,1.15f);
        hud.Quad(surface,"Surround",new Vector3(0,0,.03f),4.3f,3.7f,new Color(.018f,.05f,.079f));
        card=Group("Instructions");
        film=Group("Replay");
        cross=Group("Cross");
        hud.Quad(card,"Card",Vector3.zero,1.57f,.837f,new Color(.04f,.12f,.18f));
        hud.Quad(card,"Rule",new Vector3(0,.414f,-.001f),1.57f,.007f,mint);
        for (int i=0;i<lines.Length;i++)
        {
            lines[i]=QuestTaskNavigation.Text(card,"Line "+i,new Vector3(0,.325f-.093f*i,-.004f),
                " ",TextAnchor.MiddleCenter,1.48f,.044f);
            lines[i].color=i==0 ? mint : i==7 ? gold : light;
        }
        var frame=hud.Quad(film,"First person",new Vector3(0,.035f,0),1.04f,1.04f*684/640,Color.white);
        screen=frame.GetComponent<Renderer>();
        props.SetColor("_BaseColor",Color.white);
        props.SetColor("_Color",Color.white);
        status=QuestTaskNavigation.Text(film,"Viewing",new Vector3(0,-.586f,0),
            " ",TextAnchor.MiddleCenter,1.36f,.037f);
        status.color=mint;
        hud.Quad(cross,"Horizontal",Vector3.zero,.044f,.004f,Color.white);
        hud.Quad(cross,"Vertical",Vector3.back*.001f,.004f,.044f,Color.white);
        if (!screen.sharedMaterial.HasProperty("_BaseMap") && !screen.sharedMaterial.HasProperty("_MainTex"))
        {
            Message("Replay unavailable","Check the picture material","Ask the researcher for assistance");
            throw new InvalidOperationException("The study surface cannot display textures");
        }
        Message("Stack9   /   Observation only","Connecting to workstation","Please wait");
    }
    private Transform Group(string name)
    {
        var t=new GameObject(name).transform;
        t.SetParent(surface,false);
        return t;
    }
    private void Select(Transform tr)
    {
        film.gameObject.SetActive(tr==film);
        cross.gameObject.SetActive(tr==cross);
        card.gameObject.SetActive(tr==card);
        if (tr!=film) screen.SetPropertyBlock(null);
    }
    private void Card(params string[] text)
    {
        Select(card);
        for (int i=0;i<lines.Length;i++)
        {
            string s=i<text.Length ? text[i] : "";
            lines[i].gameObject.SetActive(s.Length>0);
            if (s.Length>0) ColorSortPanel.Fit(lines[i],s,1.45f,i==0 ? .048f : .042f);
        }
    }
    public void Message(string title,string message,string footer) =>
        Card(title,"","",message,"","","",footer);
    public void Ready(Packet p)
    {
        string progress=p.practice ? "Practice   "+p.index+" / 3" :
            "Block   "+p.block+" / 3      |      Trial   "+(p.index-3)+" / 18";
        Card(progress+"      |      Seated replay only",
            "Choose a route for YOU while the robot moves PICK to DROP.",
            "Prefer yellow FIRST. Green BACKUP is allowed. Grey is unavailable.",
            "Left bar = H1. Right bar = H2. Orange means occupied.",
            "Lift at 3.2 s. Check the bars from 0.5 s to just before 2.1 s.",
            "Choose, then watch again. Mark a change with the right trigger.",
            p.banner ? "PLAN UPDATED means a change. You still choose how to act." :
                "There is no change alert. Use only the replay and its cues.",
            "Right trigger   Start        /        Left menu   Interrupt a trial");
    }
    public void Fixate() => Select(cross);
    public void Picture(Texture2D image)
    {
        props.SetTexture("_BaseMap",image);
        props.SetTexture("_MainTex",image);
        screen.SetPropertyBlock(props);
    }
    public void ShowClip(string part)
    {
        Select(film);
        ColorSortPanel.Fit(status,part=="a" ? "Initial plan     /     Watch the full replay" :
            part=="b" ? "Second look     /     Right trigger if you notice a change" :
            "Alternative plan     /     Watch the full replay",1.36f,.037f);
    }
    public void Noticed() => ColorSortPanel.Fit(status,"Change marked",1.36f,.037f);
    public void Answer(Playback player)
    {
        bool look=player.Part=="b";
        int mask=player.Item.offered;
        Card(look ? "After the second look, how will you act?" :
                player.Part=="a" ? "What is your initial plan?" : "After the alternative, how will you act?",
            "Answer within 8 seconds",
            ((mask&1)==0 ? "H1 unavailable" : "X     H1")+"                 "+
                ((mask&2)==0 ? "H2 unavailable" : "A     H2"),
            "Y     Wait                 B     Unsure",
            look ? "Left trigger     Request a different route" : "",
            look ? (player.Record.notice_ns==0 ? "Right trigger     Mark a change" : "Change marked") : "",
            "",
            player.Part=="a" ? "A short replay follows after a 1.2 second pause" : "Choose once");
    }
    public void Rating(bool ease,int value)
    {
        Card("Last six trials     /     Optional     "+(ease ? "1" : "2")+" of 2",
            "",ease ? "How easy was it to predict the robot's next motion?" :
                "How much effort did it take to choose how to help?",
            ease ? "1     Very difficult                                5     Very easy" :
                "1     No effort                                5     Very demanding",
            value==0 ? "Select a rating" : value+"   /   5",
            "Right stick     Left or right","","A     Submit                 Right trigger     Skip");
    }
    public void Dispose()
    {
        if (!hud) return;
        if (Application.isPlaying) UnityEngine.Object.Destroy(hud.gameObject);
        else UnityEngine.Object.DestroyImmediate(hud.gameObject);
    }
}
