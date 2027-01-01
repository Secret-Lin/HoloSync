using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace HoloSync.HL2
{
    /// <summary>
    /// Read-only locator for one selected backend track. The fixed-size wire box
    /// marks the measured center; it is not an estimate of the object's bounds.
    /// No colliders, interaction, extrapolation, or object-state writes are used.
    /// </summary>
    public sealed class HL2TrackMarker : MonoBehaviour
    {
        public const float LocatorSize = .06f;
        public bool Visible { get; private set; }
        public Vector3 Center => transform.position;

        private Transform head, visuals;
        private TextMesh label;
        private Material lineMaterial;
        private string previousLabel;
        private static readonly Color SelectedColor = new Color(1f, .83f, .23f);
        private static readonly Color FailedColor = new Color(1f, .35f, .27f);

        public static HL2TrackMarker Create(Transform head)
        {
            // Deliberately keep this root independent of the camera and panel.
            var root = new GameObject("Selected physical track locator");
            if (head != null && head.gameObject.scene.IsValid() && head.gameObject.scene.isLoaded)
                SceneManager.MoveGameObjectToScene(root, head.gameObject.scene);
            var marker = root.AddComponent<HL2TrackMarker>();
            marker.head = head;
            marker.Build();
            marker.Hide();
            return marker;
        }

        private void Build()
        {
            var child = new GameObject("Read-only track marker");
            visuals = child.transform;
            visuals.SetParent(transform, false);
            Shader shader = Shader.Find("Unlit/Color");
            if (shader == null) throw new System.InvalidOperationException("Track locator requires Unlit/Color in the build");
            lineMaterial = new Material(shader) { color = SelectedColor };

            float half = LocatorSize / 2;
            var corners = new Vector3[8];
            for (int i = 0; i < corners.Length; i++)
                corners[i] = new Vector3((i & 1) == 0 ? -half : half,
                    (i & 2) == 0 ? -half : half, (i & 4) == 0 ? -half : half);
            for (int i = 0; i < corners.Length; i++)
                foreach (int axis in new[] { 1, 2, 4 })
                    if ((i & axis) == 0) Line("Locator edge", corners[i], corners[i | axis], .002f);

            // +Y here is the workcell's physical +Z/up, after the caller's mapping.
            var tip = new Vector3(0, half + .009f, 0);
            Line("Arrow shaft", new Vector3(0, .115f, 0), tip, .003f);
            Line("Arrow head X+", tip, tip + new Vector3(.018f, .024f, 0), .003f);
            Line("Arrow head X-", tip, tip + new Vector3(-.018f, .024f, 0), .003f);
            Line("Arrow head Z+", tip, tip + new Vector3(0, .024f, .018f), .003f);
            Line("Arrow head Z-", tip, tip + new Vector3(0, .024f, -.018f), .003f);

            var textObject = new GameObject("Selected track ID color state");
            textObject.transform.SetParent(visuals, false);
            textObject.transform.localPosition = new Vector3(0, .15f, 0);
            label = textObject.AddComponent<TextMesh>();
            label.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            label.GetComponent<Renderer>().sharedMaterial = label.font.material;
            label.fontSize = 96;
            label.anchor = TextAnchor.MiddleCenter;
            label.alignment = TextAlignment.Center;
            label.richText = false;
            label.color = SelectedColor;
        }

        private void Line(string name, Vector3 start, Vector3 end, float width)
        {
            var item = new GameObject(name);
            item.transform.SetParent(visuals, false);
            var line = item.AddComponent<LineRenderer>();
            line.sharedMaterial = lineMaterial;
            line.useWorldSpace = false;
            line.alignment = LineAlignment.View;
            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
            line.startWidth = line.endWidth = width;
            line.startColor = line.endColor = Color.white;
            line.numCapVertices = 2;
            line.shadowCastingMode = ShadowCastingMode.Off;
            line.receiveShadows = false;
        }

        /// <param name="center">Current backend center mapped into this Unity world.</param>
        /// <param name="workcellOrientationInUnity">
        /// Rotation of a Y-up drawing frame in this Unity world. Its local +Y must
        /// map to physical workcell +Z. This is a drawing-frame orientation, not a
        /// raw Z-up protocol quaternion. Local X/Z determine the locator's sides.
        /// </param>
        public void Show(Vector3 center, Quaternion workcellOrientationInUnity, string objectId, string color, string status)
        {
            if (visuals == null || !HL2FistGeometry.Finite(center) ||
                !HL2FistGeometry.Finite(workcellOrientationInUnity) || string.IsNullOrWhiteSpace(objectId))
            { Hide(); return; }
            transform.SetPositionAndRotation(center, workcellOrientationInUnity.normalized);
            var tint = status == "fail" ? FailedColor : SelectedColor;
            lineMaterial.color = tint;
            label.color = tint;
            string text = HL2ControlPanel.SingleLine(objectId) + " | " +
                HL2ControlPanel.SingleLine(color) + " | " + HL2ControlPanel.SingleLine(status);
            if (text != previousLabel)
            {
                previousLabel = text;
                HL2ControlPanel.Fit(label, text, .36f, .016f);
            }
            Visible = true;
            visuals.gameObject.SetActive(true);
            FaceHead();
        }

        public void Hide()
        {
            Visible = false;
            if (visuals != null) visuals.gameObject.SetActive(false);
        }

        private void LateUpdate() { if (Visible) FaceHead(); }
        private void FaceHead()
        {
            if (head == null || label == null) return;
            Vector3 awayFromViewer = label.transform.position - head.position;
            // TextMesh's readable face is -Z. Rotate the label only; the marker
            // center and its physical-up arrow never follow the viewer's pose.
            if (awayFromViewer.sqrMagnitude > 1e-6f && HL2FistGeometry.Finite(awayFromViewer))
                label.transform.rotation = Quaternion.LookRotation(awayFromViewer, head.up);
        }

        private void OnDisable() => Hide();
        private void OnDestroy()
        {
            if (lineMaterial != null)
                if (Application.isPlaying) Destroy(lineMaterial); else DestroyImmediate(lineMaterial);
        }
    }
}
