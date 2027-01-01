using System.Collections.Generic;
using System.Text;
using HoloSync;
using UnityEngine;

namespace HoloSync.HL2
{
    /// <summary>Read-only summary on the existing world anchor; no interactive surfaces.</summary>
    public sealed class HL2CompactStatusPanel : MonoBehaviour
    {
        public const float Width = .52f, Height = .19f;
        public ColorSortClient Client { get; private set; }
        private TextMesh[] rows;
        private readonly List<Material> materials = new List<Material>();
        private readonly string[] previous = new string[5];
        private static readonly Color White = new Color(.91f, .96f, 1f);
        private static readonly Color Warning = new Color(1f, .78f, .40f);

        public static HL2CompactStatusPanel Create(Transform parent, ColorSortClient client)
        {
            var root = new GameObject("Compact task status");
            root.transform.SetParent(parent, false);
            root.transform.localPosition = new Vector3(0, -.20f, 0);
            var panel = root.AddComponent<HL2CompactStatusPanel>();
            panel.Client = client;
            panel.Build();
            panel.Refresh();
            return panel;
        }

        private void Build()
        {
            Rect("Border", Width + .006f, Height + .006f, 0, new Color(.30f, .47f, .56f));
            Rect("Background", Width, Height, -.002f, new Color(.063f, .106f, .153f));
            rows = new TextMesh[5];
            for (int i = 0; i < rows.Length; i++)
            {
                var item = new GameObject("Summary " + i);
                item.transform.SetParent(transform, false);
                item.transform.localPosition = new Vector3(-.24f, .069f - .034f * i, -.006f);
                var text = item.AddComponent<TextMesh>();
                text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
                text.GetComponent<Renderer>().sharedMaterial = text.font.material;
                text.fontSize = 96;
                text.richText = false;
                text.anchor = TextAnchor.MiddleLeft;
                rows[i] = text;
            }
        }

        private void Rect(string name, float width, float height, float z, Color color)
        {
            var face = GameObject.CreatePrimitive(PrimitiveType.Quad);
            face.name = name;
            face.transform.SetParent(transform, false);
            face.transform.localPosition = new Vector3(0, 0, z);
            face.transform.localScale = new Vector3(width, height, 1);
            var collider = face.GetComponent<Collider>();
            collider.enabled = false;
            if (Application.isPlaying) Destroy(collider); else DestroyImmediate(collider);
            var material = new Material(Shader.Find("Unlit/Color")) { color = color };
            materials.Add(material);
            face.GetComponent<Renderer>().sharedMaterial = material;
        }

        private void Update() => Refresh();
        public void Refresh()
        {
            if (rows == null || Client == null) return;
            bool connected = Client.Connected, fresh = Client.Fresh;
            var snapshot = Client.Snapshot;
            Set(0, !connected ? "HoloSync | DISCONNECTED" : fresh ? "HoloSync | LIVE" : "HoloSync | STALE / WAIT", fresh ? new Color(.37f,.94f,.77f) : Warning);
            Set(1, snapshot != null && snapshot.task_mode == "perception_only" ? ColorSortPanel.ProgressText(snapshot, fresh) : snapshot == null ? "R --/2   G --/3   B --/4" : snapshot.progress +
                (fresh ? snapshot.complete ? "  COMPLETE" : "" : "  [OLD]"), fresh ? White : Warning);
            var active = new StringBuilder();
            int reviews = 0, failed = 0;
            if (snapshot != null)
            {
                foreach (var operation in snapshot.operations)
                {
                    if (operation.status == "awaiting_review") reviews++;
                    if (operation.status != "processing" && operation.status != "awaiting_review") continue;
                    if (active.Length > 0) active.Append("; ");
                    string actor = operation.actor == Client.Transport.deviceId ? "YOU" : Short(operation.actor);
                    active.Append(actor).Append(' ').Append(operation.color).Append(operation.status == "processing" ? " moving" : " review");
                }
                foreach (var track in snapshot.tracks) if (track.status == "fail") failed++;
            }
            Set(2, active.Length == 0 ? "No active operations" : active.ToString(), White);
            Set(3, "FAIL " + failed + "   REVIEW " + reviews + (fresh ? "" : "   last report"), failed + reviews > 0 ? Warning : White);
            Set(4, "Open LEFT hand, then hold fist to expand", new Color(.60f,.72f,.79f));
        }

        private static string Short(string value) => string.IsNullOrEmpty(value) ? "--" : value.Length <= 10 ? value : value.Substring(value.Length-8);
        private void Set(int index, string value, Color color)
        {
            value = HL2ControlPanel.SingleLine(value);
            if (previous[index] != value)
            {
                previous[index] = value;
                HL2ControlPanel.Fit(rows[index], value, .48f, index == 4 ? .0125f : .016f);
            }
            rows[index].color = color;
        }
        private void OnDestroy()
        {
            foreach (var material in materials)
                if (Application.isPlaying) Destroy(material); else DestroyImmediate(material);
        }
    }
}
