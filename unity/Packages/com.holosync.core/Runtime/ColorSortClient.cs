using System;
using System.Threading.Tasks;
using UnityEngine;

namespace HoloSync
{
    /// <summary>Authoritative color tasks on the existing scene connection. No local success inference.</summary>
    [DefaultExecutionOrder(5000)]
    public sealed class ColorSortClient : MonoBehaviour
    {
        public SharedSceneClient Transport { get; private set; }
        public readonly ColorSortState State = new ColorSortState();
        public ColorSortSnapshot Snapshot => State.Snapshot;
        public bool Busy { get; private set; }
        public bool Connected => Transport != null && Transport.IsReady;
        public bool Fresh => Connected && State.Fresh(Time.realtimeSinceStartupAsDouble);
        public string Feedback { get; private set; } = "Waiting for task backend";
        private double nextSnapshot;
        private bool requestInFlight;
        private long minimumAcknowledgedRevision;
        public bool Synchronized => Snapshot != null && Snapshot.revision >= minimumAcknowledgedRevision;

        public static ColorSortClient Ensure(SharedSceneClient transport)
        {
            var client = transport.GetComponent<ColorSortClient>();
            if (client == null) client = transport.gameObject.AddComponent<ColorSortClient>();
            client.Initialize(transport);
            return client;
        }
        public void Initialize(SharedSceneClient transport)
        {
            if (Transport == transport) return;
            Unsubscribe();
            Transport = transport;
            if (Transport != null)
            {
                Transport.ColorSortSnapshotReceived += Receive;
                Transport.Disconnected += Clear;
            }
            Clear();
        }
        private void Unsubscribe()
        {
            if (Transport == null) return;
            Transport.ColorSortSnapshotReceived -= Receive;
            Transport.Disconnected -= Clear;
        }
        private void OnDestroy() => Unsubscribe();
        private void Clear()
        {
            State.Clear(); nextSnapshot = 0; minimumAcknowledgedRevision = 0;
            Feedback = "Disconnected; task state cleared";
        }
        private void Receive(string raw)
        {
            var value = JsonUtility.FromJson<ColorSortSnapshot>(raw);
            if (value != null)
            {
                // JsonUtility creates inline objects even for missing JSON members.
                // Preserve wire absence for old servers; an explicit empty/null
                // context remains invalid and must not enable legacy world mapping.
                value.world_context = HasWorldContextMember(raw) ?
                    value.world_context ?? new ColorSortWorldContext() : null;
            }
            string oldSession = Snapshot != null ? Snapshot.color_sort_session_id : null;
            if (!State.Accept(value, Time.realtimeSinceStartupAsDouble))
                Feedback = "Rejected invalid or old task snapshot";
            else
            {
                if (oldSession != value.color_sort_session_id) minimumAcknowledgedRevision = 0;
                if (Feedback == "Waiting for task backend" || Feedback.StartsWith("Disconnected"))
                    Feedback = "Select a color before moving a physical cube";
            }
        }

        [Serializable] private sealed class JsonStringToken { public string value; }
        private static bool HasWorldContextMember(string raw)
        {
            // Inspect root member names only. Nested metadata and quoted text are
            // not world declarations. JsonUtility has already parsed the payload.
            int depth = 0;
            for (int i = 0; i < raw.Length; i++)
            {
                char c = raw[i];
                if (c == '{' || c == '[') { depth++; continue; }
                if (c == '}' || c == ']') { depth--; continue; }
                if (c != '"') continue;
                int start = i++;
                for (; i < raw.Length; i++)
                {
                    if (raw[i] == '\\') { i++; continue; }
                    if (raw[i] == '"') break;
                }
                if (i >= raw.Length) return true; // malformed input cannot qualify as legacy
                if (depth != 1) continue;
                int next = i + 1;
                while (next < raw.Length && char.IsWhiteSpace(raw[next])) next++;
                if (next >= raw.Length || raw[next] != ':') continue;
                string token = raw.Substring(start, i - start + 1);
                if (token == "\"world_context\"") return true;
                if (token.IndexOf('\\') >= 0 &&
                    JsonUtility.FromJson<JsonStringToken>("{\"value\":" + token + "}").value == "world_context") return true;
            }
            return false;
        }
        private void Update()
        {
            double now = Time.realtimeSinceStartupAsDouble;
            if (Connected && !requestInFlight && now >= nextSnapshot)
            {
                nextSnapshot = now + .5;
                _ = RequestSnapshot();
            }
        }
        private async Task RequestSnapshot()
        {
            requestInFlight = true;
            try { await Transport.RequestColorSortSnapshot(); }
            catch (Exception ex) { Feedback = "Task subscription: " + ex.Message; }
            finally { requestInFlight = false; }
        }

        public bool HasOwnActiveOperation()
        {
            if (Snapshot == null || Transport == null) return false;
            foreach (var operation in Snapshot.operations)
                if (operation.actor == Transport.deviceId && (operation.status == "processing" || operation.status == "awaiting_review")) return true;
            return false;
        }
        public Task<bool> StartColor(string color) => Execute(new SceneCommand { type = "color_operation_start", color = color }, true, true);
        public Task<bool> End(string operationId) => Execute(new SceneCommand { type = "color_operation_end", operation_id = operationId,
            reason = "Human ended operation; backend review required" }, false);
        public Task<bool> Review(string operationId, bool resume) => Execute(new SceneCommand { type = "color_operation_review", operation_id = operationId,
            decision = resume ? "resume" : "cancel", reason = "Human review from visible task panel" }, resume);
        public Task<bool> MarkFailed(string objectId) => Execute(new SceneCommand { type = "color_manual_feedback", object_id = objectId,
            verdict = "fail", confidence = 1, reason = "Human marked selected visible track as incorrect" }, true);
        public Task<bool> Recover(string objectId) => Execute(new SceneCommand { type = "color_recover", object_id = objectId,
            reason = "Human taking selected failed object for recovery" }, true, true);

        private async Task<bool> Execute(SceneCommand command, bool freshRequired, bool newOperation = false)
        {
            if (Busy) return false;
            if (!Connected || Snapshot == null) { Feedback = "Connect and wait for backend task state"; return false; }
            if (!Synchronized) { Feedback = "Waiting for authoritative state after last command"; return false; }
            if (freshRequired && !Fresh) { Feedback = "Observation stale; wait for cameras"; return false; }
            if (newOperation && HasOwnActiveOperation()) { Feedback = "End or review your current operation first"; return false; }
            string session = Snapshot.color_sort_session_id;
            command.color_sort_session_id = session;
            Busy = true;
            try
            {
                var answer = await Transport.Command(command);
                if (!Connected || Snapshot == null || Snapshot.color_sort_session_id != session)
                    throw new InvalidOperationException("Session changed; inspect current task state before retrying");
                if (answer.type != "color_ack") throw new InvalidOperationException("Unexpected task acknowledgement");
                minimumAcknowledgedRevision = Math.Max(minimumAcknowledgedRevision, answer.revision);
                Feedback = "Backend accepted " + command.type.Substring(6).Replace('_', ' ');
                await Transport.RequestColorSortSnapshot();
                return true;
            }
            catch (Exception ex) { Feedback = ex.Message; return false; }
            finally { Busy = false; }
        }
    }
}
