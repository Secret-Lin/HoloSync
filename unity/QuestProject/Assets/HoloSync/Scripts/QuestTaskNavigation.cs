using HoloSync;
using UnityEngine;

/// <summary>Local navigation stays available even when the task service or registration is unavailable.</summary>
public sealed class QuestTaskNavigation : MonoBehaviour
{
    private static readonly Color Ink = new Color(.91f, .96f, 1f);
    private static readonly Color Accent = new Color(.42f, .83f, .96f);
    private Material surfaceMaterial;
    private MaterialPropertyBlock colors;

    public static QuestTaskNavigation Create(Transform parent)
    {
        var root = new GameObject("Stack9 panel");
        root.transform.SetParent(parent, false);
        var nav = root.AddComponent<QuestTaskNavigation>();
        Shader shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null) shader = Shader.Find("Unlit/Color");
        nav.surfaceMaterial = new Material(shader);
        nav.colors = new MaterialPropertyBlock();
        return nav;
    }

    internal Transform Button(Transform parent, string label, float x, float y, float width)
    {
        // Only the visible rectangle accepts a ray. No colliders are added to the shared workspace.
        var edge = Quad(parent, label, new Vector3(x, y, -.018f), width, .046f, Accent);
        Quad(edge, "Face", new Vector3(0, 0, -.001f), .97f, .88f, new Color(.086f, .255f, .369f));
        var text = Text(parent, label + " label", new Vector3(x, y, -.022f), label,
            TextAnchor.MiddleCenter, width - .015f, .018f);
        text.transform.SetParent(edge, true);
        return edge;
    }

    internal Transform Quad(Transform parent, string name, Vector3 p, float width, float height, Color color)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Quad);
        go.name = name;
        go.transform.SetParent(parent, false);
        go.transform.localPosition = p;
        go.transform.localScale = new Vector3(width, height, 1);
        var collider = go.GetComponent<Collider>();
        collider.enabled = false;
        if (Application.isPlaying) Destroy(collider); else DestroyImmediate(collider);
        var renderer = go.GetComponent<Renderer>();
        renderer.sharedMaterial = surfaceMaterial;
        Paint(renderer, color);
        return go.transform;
    }

    internal void Paint(Renderer renderer, Color color)
    {
        colors.SetColor("_BaseColor", color);
        colors.SetColor("_Color", color);
        renderer.SetPropertyBlock(colors);
    }

    internal static TextMesh Text(Transform parent, string name, Vector3 p, string value, TextAnchor anchor,
        float width, float height)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.transform.localPosition = p;
        var text = go.AddComponent<TextMesh>();
        text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        go.GetComponent<Renderer>().sharedMaterial = text.font.material;
        text.fontSize = 96;
        text.anchor = anchor;
        text.color = Ink;
        text.richText = false;
        ColorSortPanel.Fit(text, value, width, height);
        return text;
    }

    private void OnDestroy()
    {
        if (surfaceMaterial == null) return;
        if (Application.isPlaying) Destroy(surfaceMaterial); else DestroyImmediate(surfaceMaterial);
    }
}
