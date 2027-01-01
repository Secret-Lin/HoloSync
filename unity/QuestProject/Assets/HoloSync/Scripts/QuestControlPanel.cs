using System;
using TMPro;
using UnityEngine;

/// <summary>Right-controller status panel. Action cards describe physical keys; they never intercept object rays.</summary>
public sealed class QuestControlPanel : MonoBehaviour
{
    [Serializable]
    public sealed class Shortcut
    {
        public Renderer face, outline;
        public TMP_Text title;
        public Color faceColor, outlineColor;
    }

    public TMP_Text[] rows;
    public TMP_Text[] feedbackLines;
    public Shortcut[] shortcuts;
    private readonly float[] flashUntil = new float[3];
    private MaterialPropertyBlock properties;
    private string previousFeedback;
    private static readonly Color Normal = new Color(.91f, .96f, 1f);
    private static readonly Color Good = new Color(.37f, .94f, .77f);
    private static readonly Color Waiting = new Color(1f, .78f, .40f);

    public void Present(string connection, string endpoint, string registration, string pose,
        int count, string aim, string message, bool connected, bool registered,
        bool rightTracked, bool leftTracked, bool holding, bool target, bool busy)
    {
        Row(0, connection, connected ? Good : Waiting);
        Row(1, endpoint, Normal);
        Row(2, registration, registered ? Good : Waiting);
        Row(3, rightTracked ? (leftTracked ? "Right + left tracked" : "Right tracked / left unavailable") : "Right controller not tracked",
            rightTracked ? Normal : Waiting);
        Row(4, pose, Normal);
        Row(5, count + "   /   " + aim, Normal);
        Feedback(message);
        shortcuts[0].title.text = connected ? "Disconnect" : "Connect";
        ShowShortcut(0, rightTracked);
        ShowShortcut(1, connected && registered && rightTracked && leftTracked && !holding && !busy);
        ShowShortcut(2, connected && registered && rightTracked && (holding || target) && !busy);
    }

    public void Flash(int index) { if (index >= 0 && index < flashUntil.Length) flashUntil[index] = Time.unscaledTime + .22f; }
    private void OnDisable() => Array.Clear(flashUntil, 0, flashUntil.Length);

    private void Feedback(string value)
    {
        value = SingleLine(value);
        if (previousFeedback == value) return;
        previousFeedback = value;
        var first = feedbackLines[0];
        int split = value.Length;
        if (first.GetPreferredValues(value, Mathf.Infinity, Mathf.Infinity).x > .700f)
        {
            int lo = 0, hi = value.Length;
            while (lo < hi)
            {
                int mid = (lo + hi + 1) / 2;
                if (first.GetPreferredValues(value.Substring(0, mid), Mathf.Infinity, Mathf.Infinity).x <= .690f) lo = mid;
                else hi = mid - 1;
            }
            split = lo;
            int word = split > 0 ? value.LastIndexOf(' ', split - 1, split) : -1;
            if (word > split / 2) split = word;
        }
        first.text = value.Substring(0, split).TrimEnd();
        feedbackLines[1].text = value.Substring(split).TrimStart();
    }

    public void Follow(Transform anchor, Transform viewer, Vector3 offset, float scale)
    {
        if (anchor == null || viewer == null) return;
        transform.position = anchor.TransformPoint(offset);
        // Text and quads are viewed from their local -Z side, with upright, unmirrored text.
        Vector3 awayFromViewer = transform.position - viewer.position;
        if (awayFromViewer.sqrMagnitude > 1e-6f)
            transform.rotation = Quaternion.LookRotation(awayFromViewer.normalized, Vector3.up);
        transform.localScale = Vector3.one * Mathf.Clamp(scale, .25f, 1f);
    }

    private void Row(int index, string value, Color color)
    {
        value = SingleLine(value);
        if (rows[index].text != value) rows[index].text = value;
        rows[index].color = color;
    }

    private void ShowShortcut(int index, bool available)
    {
        var shortcut = shortcuts[index];
        bool pressed = Time.unscaledTime < flashUntil[index];
        SetColor(shortcut.face, pressed ? Color.Lerp(shortcut.faceColor, Color.white, .2f) : available ? shortcut.faceColor :
            Color.Lerp(shortcut.faceColor, new Color(.07f, .10f, .14f), .65f));
        SetColor(shortcut.outline, pressed ? Color.white : Color.Lerp(shortcut.outlineColor,
            new Color(.32f, .40f, .48f), available ? 0 : .55f));
        shortcut.title.color = available || pressed ? Color.white : new Color(.64f, .70f, .76f);
    }

    private void SetColor(Renderer target, Color color)
    {
        if (properties == null) properties = new MaterialPropertyBlock();
        properties.SetColor("_BaseColor", color);
        target.SetPropertyBlock(properties);
    }

    public static string SingleLine(string value) => string.IsNullOrWhiteSpace(value) ? "--" :
        value.Replace('\n', ' ').Replace('\r', ' ').Replace('\t', ' ');
}
