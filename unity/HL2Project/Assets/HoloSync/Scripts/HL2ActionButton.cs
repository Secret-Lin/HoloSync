using UnityEngine;
namespace HoloSync.HL2
{
    public sealed class HL2ActionButton : MonoBehaviour
    {
        public string action;
        public Renderer face, outline;
        public TextMesh label;
        public Color faceColor, outlineColor;
        private MaterialPropertyBlock properties;
        private bool initialized, lastFocused, lastAvailable;
        public void SetVisual(bool focused, bool available, string title = null)
        {
            if (label != null && title != null && label.text != title)
                HL2ControlPanel.Fit(label, title, .205f, .020f);
            if (initialized && lastFocused == focused && lastAvailable == available) return;
            initialized = true; lastFocused = focused; lastAvailable = available;
            bool highlight = focused && available;
            SetColor(face, available ? (highlight ? Color.Lerp(faceColor, Color.white, .2f) : faceColor)
                : Color.Lerp(faceColor, new Color(.07f, .10f, .14f), .65f));
            SetColor(outline, highlight ? Color.white : Color.Lerp(outlineColor, new Color(.32f, .40f, .48f), available ? 0 : .55f));
            if (label != null) label.color = available ? Color.white : new Color(.64f, .70f, .76f);
        }
        private void SetColor(Renderer target, Color value)
        {
            if (target == null) return;
            if (properties == null) properties = new MaterialPropertyBlock();
            properties.SetColor("_Color", value);
            target.SetPropertyBlock(properties);
        }
    }
}
