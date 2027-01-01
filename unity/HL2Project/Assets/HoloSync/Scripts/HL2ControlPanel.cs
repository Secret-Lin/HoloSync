using UnityEngine;

namespace HoloSync.HL2
{
    /// <summary>Bounded status rows and a separate action area for the world-anchored panel.</summary>
    public sealed class HL2ControlPanel : MonoBehaviour
    {
        public const float ViewDistance = 1.35f;
        public const float VerticalOffset = -.01f;
        public TextMesh[] rows;
        public TextMesh[] feedbackLines;
        public HL2ActionButton[] buttons;
        private static readonly Color White = new Color(.91f, .96f, 1f);
        private static readonly Color Good = new Color(.37f, .94f, .77f);
        private static readonly Color Waiting = new Color(1f, .78f, .40f);
        private TextMesh[] lastRows, lastFeedbackLines;
        private string[] previousRows;

        public void Present(string connection, string server, string registration, string sensors,
            string pose, int count, string interaction, string feedback, bool connected,
            bool registered, bool selected, bool busy, HL2ActionButton focused)
        {
            Row(0, connection, connected ? Good : Waiting);
            Row(1, server, White);
            Row(2, registration, registered ? Good : Waiting);
            Row(3, sensors, White);
            Row(4, pose, White);
            Row(5, count + "   /   " + interaction, White);
            Feedback(feedback);
            foreach (var button in buttons)
            {
                bool available = !busy && (button.action == "connect" || button.action == "task" ||
                    (connected && registered && (button.action != "delete" || selected)));
                button.SetVisual(button == focused, available,
                    button.action == "connect" ? (connected ? "Disconnect" : "Connect") : null);
            }
        }

        private void Row(int index, string value, Color color)
        {
            var row = rows[index];
            value = SingleLine(value);
            if (lastRows != rows) { lastRows = rows; previousRows = new string[rows.Length]; }
            if (previousRows[index] != value)
            {
                // Store the full value separately so clipped rows are not rebuilt every frame.
                previousRows[index] = value;
                Fit(row, value, .548f, .018f);
            }
            row.color = color;
        }

        private string previousFeedback;
        private void Feedback(string value)
        {
            value = SingleLine(value);
            if (lastFeedbackLines != feedbackLines) { lastFeedbackLines = feedbackLines; previousFeedback = null; }
            if (previousFeedback == value) return;
            previousFeedback = value;
            int split = value.Length;
            Fit(feedbackLines[0], value, .700f, .017f, false);
            if (feedbackLines[0].GetComponent<Renderer>().localBounds.size.x > .700f)
            {
                while (split > 0)
                {
                    split--;
                    feedbackLines[0].text = value.Substring(0, split);
                    if (feedbackLines[0].GetComponent<Renderer>().localBounds.size.x <= .690f) break;
                }
                int word = value.LastIndexOf(' ', Mathf.Max(0, split - 1), split);
                if (word > split / 2) split = word;
            }
            Fit(feedbackLines[0], value.Substring(0, split).TrimEnd(), .700f, .017f);
            Fit(feedbackLines[1], value.Substring(split).TrimStart(), .700f, .017f);
        }

        public static string SingleLine(string value)
        {
            return string.IsNullOrWhiteSpace(value) ? "--" : value.Replace('\n', ' ').Replace('\r', ' ').Replace('\t', ' ');
        }

        public static void Fit(TextMesh text, string value, float width, float height, bool clip = true)
        {
            // Measure a common cap-height, not the individual value: every row has the same font size.
            text.characterSize = .01f;
            text.text = "Ag";
            float measured = text.GetComponent<Renderer>().localBounds.size.y;
            if (measured > 0) text.characterSize *= height / measured;
            text.text = value;
            if (!clip || text.GetComponent<Renderer>().localBounds.size.x <= width) return;
            int length = value.Length;
            do { length--; text.text = value.Substring(0, length).TrimEnd() + "..."; }
            while (length > 0 && text.GetComponent<Renderer>().localBounds.size.x > width);
        }
    }
}
