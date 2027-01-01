using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEngine;

namespace HoloSync
{
    /// <summary>Non-spatial task UI. Workcell coordinates are labels, never headset poses.</summary>
    public sealed class ColorSortPanel : MonoBehaviour
    {
        public ColorSortClient Client { get; private set; }
        public event Action ModeSwitch;
        public event Action ConnectRequested;
        public const float Width = .8f, Height = .6f;
        private readonly List<ButtonView> buttons = new List<ButtonView>();
        private readonly List<Material> materials = new List<Material>();
        private TextMesh[] rows;
        private string selectedTrack, selectedOperation;
        private int generation = -1;
        // A selection belongs to the current backend session, including while
        // this panel is folded and its Update does not run.
        public string SelectedTrackId => Client != null && generation == Client.State.Generation ? selectedTrack : null;
        public ColorSortTrack SelectedTrack => SelectedTrackId == null ? null : Track();
        private ButtonView focused;
        private string[] previousRows;
        private TextMesh hint;
        public void SetInteractionHint(string value)
        { if (hint != null) Fit(hint, value, .73f, .0125f); }
        private static readonly Color White = new Color(.91f, .96f, 1);
        private static readonly Color Good = new Color(.37f, .94f, .77f);
        private static readonly Color Warn = new Color(1, .78f, .40f);
        private sealed class ButtonView
        {
            public string action;
            public Collider hit;
            public Renderer face, border;
            public TextMesh label;
        }

        public static ColorSortPanel Create(Transform parent, ColorSortClient client)
        {
            var root = new GameObject("Color sort task panel");
            root.transform.SetParent(parent, false);
            var panel = root.AddComponent<ColorSortPanel>();
            panel.Client = client;
            panel.Build();
            return panel;
        }

        private void Build()
        {
            Rect("Outline", new Vector3(0, 0, 0), new Vector2(.806f, .606f), new Color(.30f, .47f, .56f));
            Rect("Background", new Vector3(0, 0, -.002f), new Vector2(Width, Height), new Color(.063f, .106f, .153f));
            Text("Title", new Vector2(-.363f, .265f), "HoloSync | COLOR STACK TASK", .726f, .025f, White);
            rows = new TextMesh[6];
            previousRows = new string[6];
            for (int i = 0; i < rows.Length; i++)
                rows[i] = Text("Row " + i, new Vector2(-.363f, .225f - i * .033f), "--", .726f, .017f, White);
            string[] labels = { "Start RED", "Start GREEN", "Start BLUE", "Next track", "Mark FAIL", "Recover", "Next operation", "End / review", "Resume", "Connect", "Cancel op", "Shared scene" };
            string[] actions = { "red", "green", "blue", "track", "fail", "recover", "operation", "end", "resume", "connect", "cancel", "mode" };
            for (int i = 0; i < labels.Length; i++)
            {
                float x = (i % 3 - 1) * .253f, y = -.012f - i / 3 * .069f;
                var border = Rect(labels[i] + " border", new Vector3(x, y, -.006f), new Vector2(.231f, .059f), new Color(.42f, .83f, .96f));
                var face = Rect(labels[i], new Vector3(x, y, -.008f), new Vector2(.225f, .053f), new Color(.086f, .255f, .369f));
                var hit = face.gameObject.AddComponent<BoxCollider>(); hit.size = new Vector3(1, 1, .01f);
                buttons.Add(new ButtonView { action = actions[i], hit = hit, face = face, border = border,
                    label = Text(labels[i] + " label", new Vector2(x, y), labels[i], .205f, .016f, White, TextAnchor.MiddleCenter) });
            }
            hint = Text("Hint", new Vector2(0, -.270f), "Pinch a button. End / review never declares success.", .73f, .0125f, new Color(.60f, .72f, .79f), TextAnchor.MiddleCenter);
            Refresh();
        }

        public bool Hover(Ray ray)
        {
            focused = Pick(ray);
            return focused != null;
        }
        public bool TryActivate(Ray ray)
        {
            var button = Pick(ray);
            if (button == null) return false;
            if (Available(button.action)) Activate(button.action);
            return true; // A disabled task control still consumes the click.
        }
        private ButtonView Pick(Ray ray)
        {
            // An absent controller ray clears hover without calling PhysX.
            if (!isActiveAndEnabled || !(ray.direction.sqrMagnitude > 0f)) return null;
            ButtonView best = null; float distance = 5;
            foreach (var button in buttons)
                if (button.hit.Raycast(ray, out var hit, distance)) { best = button; distance = hit.distance; }
            return best;
        }
        private ColorSortTrack Track()
        {
            if (SelectedTrackId == null || Client.Snapshot == null) return null;
            foreach (var track in Client.Snapshot.tracks) if (track.object_id == selectedTrack) return track;
            return null;
        }
        private ColorSortOperation Operation()
        {
            if (Client == null || Client.Snapshot == null) return null;
            foreach (var operation in Client.Snapshot.operations) if (operation.operation_id == selectedOperation) return operation;
            return null;
        }
        private bool Available(string action)
        {
            if (action == "mode") return true;
            if (Client == null || Client.Busy) return false;
            if (action == "connect") return true;
            if (!Client.Connected || Client.Snapshot == null || !Client.Synchronized) return false;
            if (generation != Client.State.Generation) return false;
            var operation = Operation(); var track = Track();
            switch (action)
            {
                case "red": case "green": case "blue": return Client.Fresh && !Client.HasOwnActiveOperation();
                case "track": return Client.Fresh && Client.Snapshot.tracks.Length > 0;
                case "operation": return Client.Snapshot.operations.Length > 0;
                case "fail": return Client.Fresh && track != null;
                case "recover": return Client.Fresh && track != null && track.status == "fail" && !Client.HasOwnActiveOperation();
                case "end": return operation != null && operation.status == "processing" && operation.actor == Client.Transport.deviceId;
                case "resume": return Client.Fresh && operation != null && operation.status == "awaiting_review";
                case "cancel": return operation != null && operation.status == "awaiting_review";
                default: return false;
            }
        }
        private void Activate(string action)
        {
            switch (action)
            {
                case "red": case "green": case "blue": selectedOperation = null; _ = Client.StartColor(action); break;
                case "fail": _ = Client.MarkFailed(selectedTrack); break;
                case "recover": selectedOperation = null; _ = Client.Recover(selectedTrack); break;
                case "end": _ = Client.End(selectedOperation); break;
                case "resume": _ = Client.Review(selectedOperation, true); break;
                case "cancel": _ = Client.Review(selectedOperation, false); break;
                case "mode": ModeSwitch?.Invoke(); break;
                case "connect":
                    if (ConnectRequested != null) ConnectRequested();
                    else if (Client.Connected) Client.Transport.Disconnect();
                    else Client.Transport.Connect();
                    break;
                case "track":
                    var tracks = Client.Snapshot.tracks; int ti = Array.FindIndex(tracks, t => t.object_id == selectedTrack);
                    selectedTrack = tracks[(ti + 1) % tracks.Length].object_id;
                    break;
                case "operation":
                    var operations = Client.Snapshot.operations; int oi = Array.FindIndex(operations, op => op.operation_id == selectedOperation);
                    selectedOperation = operations[(oi + 1) % operations.Length].operation_id;
                    break;
            }
            Refresh();
        }
        private void Update() => Refresh();
        public void Refresh()
        {
            if (rows == null || Client == null) return;
            if (generation != Client.State.Generation)
            {
                generation = Client.State.Generation; selectedTrack = selectedOperation = null;
            }
            var snapshot = Client.Snapshot;
            if (snapshot != null && selectedOperation == null)
                foreach (var op in snapshot.operations)
                    if (op.actor == Client.Transport.deviceId && (op.status == "processing" || op.status == "awaiting_review"))
                    { selectedOperation = op.operation_id; break; }
            bool fresh = Client.Fresh;
            string cameraStatus = "CAMERAS: WAITING FOR FIRST FRAME";
            if (!Client.Connected) cameraStatus = "NETWORK: " + Client.Transport.Status;
            else if (snapshot != null && snapshot.HasObservation)
            {
                string age = Client.State.Age(Time.realtimeSinceStartupAsDouble).ToString("F2", CultureInfo.InvariantCulture);
                cameraStatus = "CAMERAS: " + (fresh ? "FRESH" : "STALE / WAIT") + "   age " + age + " s";
            }
            SetRow(0, cameraStatus, fresh ? Good : Warn);
            SetRow(1, ProgressText(snapshot, fresh), fresh ? White : Warn);
            var operation = Operation();
            SetRow(2, operation == null ? "OP: none selected" : "OP: " + Short(operation.actor) + "  " + operation.color + "  " + operation.status, White);
            var peers = new StringBuilder("TEAM: ");
            if (snapshot != null)
                foreach (var op in snapshot.operations)
                    if (op.operation_id != selectedOperation && (op.status == "processing" || op.status == "awaiting_review"))
                        peers.Append(Short(op.actor)).Append(' ').Append(op.color).Append(' ').Append(op.status == "processing" ? "moving" : "review").Append("; ");
            if (peers.Length == 6) peers.Append("no active operations");
            SetRow(3, peers.ToString(), White);
            var track = Track();
            SetRow(4, track == null ? (selectedTrack == null ? "TRACK: press Next track to select" : "TRACK: disappeared; select a new handle") :
                "TRACK: " + Short(track.object_id) + "  " + track.color + "  " + track.status + TrackPosition(snapshot, track), fresh ? White : Warn);
            SetRow(5, Client.Feedback, White);
            foreach (var button in buttons)
            {
                bool available = Available(button.action), hover = focused == button && available;
                button.face.sharedMaterial.color = available ? (hover ? new Color(.19f, .40f, .54f) : new Color(.086f, .255f, .369f)) : new Color(.08f, .12f, .16f);
                button.border.sharedMaterial.color = hover ? White : available ? new Color(.42f, .83f, .96f) : new Color(.27f, .34f, .39f);
                button.label.color = available ? White : new Color(.47f, .54f, .60f);
                if (button.action == "connect") Fit(button.label, Client.Connected ? "Disconnect" : "Connect", .205f, .016f);
            }
        }
        public static string ProgressText(ColorSortSnapshot snapshot, bool fresh)
        {
            if (snapshot == null) return "R -- / 2    G -- / 3    B -- / 4";
            if (snapshot.task_mode == "perception_only")
            {
                int red = 0, green = 0, blue = 0;
                foreach (var track in snapshot.tracks)
                { if (track.color == "red") red++; else if (track.color == "green") green++; else if (track.color == "blue") blue++; }
                string method = snapshot.observation_method == "quest_rgbd" ? " | RGB-D" :
                    snapshot.observation_method == "quest_rgb_known_size" ? " | RGB size est." : "";
                return "VISIBLE R " + red + " G " + green + " B " + blue + method + " | targets unset" + (fresh ? "" : " [OLD]");
            }
            return snapshot.progress + (fresh ? snapshot.complete ? "    COMPLETE" : "    observed" : "    last report");
        }
        private static string TrackPosition(ColorSortSnapshot snapshot, ColorSortTrack track)
        {
            if (snapshot.world_context != null && snapshot.world_context.mode == "ots" &&
                snapshot.world_context.transform_available && track.world_position != null && track.world_position.Length == 3)
                return " OTS" + Position(track.world_position);
            return (snapshot.frame_id == "headset_local_world" ? " LOCAL" : " TASK") + Position(track.position);
        }
        private static string Position(float[] p) => p == null || p.Length != 3 ? "" :
            "  (" + p[0].ToString("F3", CultureInfo.InvariantCulture) + "," + p[1].ToString("F3", CultureInfo.InvariantCulture) + "," + p[2].ToString("F3", CultureInfo.InvariantCulture) + ")m";
        private static string Short(string value) => string.IsNullOrEmpty(value) ? "--" : value.Length <= 10 ? value : value.Substring(Math.Max(0, value.Length - 8));
        private void SetRow(int index, string value, Color color)
        {
            value = (value ?? "--").Replace('\n', ' ').Replace('\r', ' ').Replace('\t', ' ');
            if (previousRows[index] != value) { previousRows[index] = value; Fit(rows[index], value, .726f, .017f); }
            rows[index].color = color;
        }
        private Renderer Rect(string title, Vector3 position, Vector2 size, Color color)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Quad); go.name = title;
            go.transform.SetParent(transform, false); go.transform.localPosition = position;
            go.transform.localScale = new Vector3(size.x, size.y, 1);
            if (Application.isPlaying) Destroy(go.GetComponent<Collider>()); else DestroyImmediate(go.GetComponent<Collider>());
            Shader shader = UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline != null ?
                Shader.Find("Universal Render Pipeline/Unlit") : Shader.Find("Unlit/Color");
            if (shader == null) shader = Shader.Find("Unlit/Color");
            if (shader == null) shader = Shader.Find("Universal Render Pipeline/Unlit");
            if (shader == null) throw new InvalidOperationException("Include an unlit panel shader in the build");
            var material = new Material(shader) { color = color };
            materials.Add(material);
            var renderer = go.GetComponent<Renderer>(); renderer.sharedMaterial = material;
            return renderer;
        }
        private TextMesh Text(string title, Vector2 position, string value, float width, float height, Color color, TextAnchor anchor = TextAnchor.MiddleLeft)
        {
            var go = new GameObject(title); go.transform.SetParent(transform, false);
            go.transform.localPosition = new Vector3(position.x, position.y, -.014f);
            var text = go.AddComponent<TextMesh>(); text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            text.GetComponent<Renderer>().sharedMaterial = text.font.material;
            text.fontSize = 96; text.anchor = anchor; text.richText = false; text.color = color;
            Fit(text, value, width, height); return text;
        }
        public static void Fit(TextMesh text, string value, float width, float height)
        {
            text.characterSize = .01f; text.text = "Ag";
            float measured = text.GetComponent<Renderer>().localBounds.size.y;
            if (measured > 0) text.characterSize *= height / measured;
            text.text = value;
            int length = value.Length;
            while (length > 0 && text.GetComponent<Renderer>().localBounds.size.x > width)
            { length--; text.text = value.Substring(0, length).TrimEnd() + "..."; }
        }
        private void OnDestroy()
        {
            foreach (var material in materials)
                if (Application.isPlaying) Destroy(material); else DestroyImmediate(material);
        }
    }
}
