using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace HoloSync
{
    public sealed class SharedSceneClient : MonoBehaviour
    {
        public string serverUri = "ws://127.0.0.1:8765";
        public string deviceId;
        public bool IsReady { get; private set; }
        public string Status { get; private set; } = "Disconnected";
        public event Action<SceneMessage> SnapshotReceived;
        public event Action<string> ColorSortSnapshotReceived;
        public event Action Disconnected;
        private ClientWebSocket socket;
        private CancellationTokenSource lifetime;
        private readonly ConcurrentQueue<string> incoming = new ConcurrentQueue<string>();
        private readonly Dictionary<string, TaskCompletionSource<SceneMessage>> pending = new Dictionary<string, TaskCompletionSource<SceneMessage>>();
        private readonly SemaphoreSlim sendGate = new SemaphoreSlim(1, 1);
        private bool connecting;

        public async void Connect()
        {
            if (connecting || lifetime != null) return;
            if (string.IsNullOrWhiteSpace(deviceId)) deviceId = Guid.NewGuid().ToString("N");
            if (!Uri.TryCreate(serverUri, UriKind.Absolute, out Uri uri) || (uri.Scheme != "ws" && uri.Scheme != "wss"))
            { Status = "Invalid server URI"; return; }
            connecting = true;
            CancellationTokenSource connectionLifetime = null;
            try
            {
                // Keep construction inside the try block: on UWP/IL2CPP even
                // creating the WebSocket can fail before the first await. Since
                // Connect is async void, an exception there would otherwise
                // escape into Unity's player loop and terminate the app.
                connectionLifetime = new CancellationTokenSource();
                lifetime = connectionLifetime;
                CancellationToken token = connectionLifetime.Token;
                ClientWebSocket active = new ClientWebSocket();
                socket = active;
                Status = "Connecting";
                using (var timeout = CancellationTokenSource.CreateLinkedTokenSource(token))
                {
                    timeout.CancelAfter(8000);
                    await active.ConnectAsync(uri, timeout.Token);
                }
                await Send(new SceneCommand { type = "hello", device_id = deviceId }, token);
                Status = "Waiting for scene";
                _ = Receive(active, token);
            }
            catch (Exception ex)
            {
                Debug.LogException(ex);
                if (connectionLifetime == null || !connectionLifetime.IsCancellationRequested)
                    Disconnect("Connection failed: " + ex.Message);
            }
            finally { connecting = false; }
        }

        private async Task Receive(ClientWebSocket active, CancellationToken token)
        {
            byte[] buffer = new byte[8192];
            try
            {
                while (!token.IsCancellationRequested)
                {
                    using (var stream = new MemoryStream())
                    {
                        WebSocketReceiveResult result;
                        do
                        {
                            result = await active.ReceiveAsync(new ArraySegment<byte>(buffer), token).ConfigureAwait(false);
                            if (result.MessageType == WebSocketMessageType.Close) throw new IOException("Server closed connection");
                            if (result.MessageType != WebSocketMessageType.Text) throw new IOException("Expected text message");
                            stream.Write(buffer, 0, result.Count);
                            if (stream.Length > 4 * 1024 * 1024) throw new IOException("Snapshot too large");
                        } while (!result.EndOfMessage);
                        if (incoming.Count > 256) throw new IOException("Incoming queue overloaded");
                        if (!token.IsCancellationRequested) incoming.Enqueue(Encoding.UTF8.GetString(stream.ToArray()));
                    }
                }
            }
            catch (Exception ex)
            {
                if (!token.IsCancellationRequested) incoming.Enqueue("!" + ex.Message);
            }
        }

        private void Update() => ProcessIncoming();

        // Public so editor-only checks can pump messages without invoking engine lifecycle methods.
        public void ProcessIncoming()
        {
            for (int count = 0; count < 64 && incoming.TryDequeue(out string raw); count++)
            {
                if (raw.StartsWith("!")) { Disconnect(raw.Substring(1)); break; }
                try
                {
                    SceneMessage message = JsonUtility.FromJson<SceneMessage>(raw);
                    if (message.protocol_version != 1) throw new IOException("Unsupported protocol");
                    if (message.type == "color_sort_snapshot")
                    {
                        // Preserve the independent workcell frame. This message
                        // must never enter SharedSceneView's ots_world mapping.
                        ColorSortSnapshotReceived?.Invoke(raw);
                    }
                    else if (message.type == "snapshot")
                    {
                        if (message.frame_id != "ots_world") throw new IOException("Unexpected coordinate frame");
                        IsReady = true;
                        Status = "Connected";
                        SnapshotReceived?.Invoke(message);
                    }
                    else if (!string.IsNullOrEmpty(message.request_id) && pending.TryGetValue(message.request_id, out var completion))
                    {
                        pending.Remove(message.request_id);
                        if (message.type == "error") completion.TrySetException(new InvalidOperationException(message.message));
                        else completion.TrySetResult(message);
                    }
                    else if (message.type == "error") Disconnect(message.message);
                }
                catch (Exception ex) { Disconnect("Protocol error: " + ex.Message); break; }
            }
        }

        public async Task<SceneMessage> Command(SceneCommand command)
        {
            if (!IsReady || lifetime == null) throw new InvalidOperationException("Not connected");
            command.request_id = Guid.NewGuid().ToString("N");
            var completion = new TaskCompletionSource<SceneMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
            pending.Add(command.request_id, completion);
            try
            {
                await Send(command, lifetime.Token);
                if (await Task.WhenAny(completion.Task, Task.Delay(5000)) != completion.Task)
                {
                    Disconnect("Command timed out; reconnect to resync");
                    throw new TimeoutException("Command timed out");
                }
                return await completion.Task;
            }
            finally { pending.Remove(command.request_id); }
        }

        public Task RequestColorSortSnapshot()
        {
            if (!IsReady || lifetime == null) throw new InvalidOperationException("Not connected");
            // Snapshot replies are broadcasts without request_id, not ACKs.
            return Send(new SceneCommand { type = "color_sort_snapshot", request_id = Guid.NewGuid().ToString("N") }, lifetime.Token);
        }

        private async Task Send(SceneCommand command, CancellationToken token)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(JsonUtility.ToJson(command));
            await sendGate.WaitAsync(token);
            try { await socket.SendAsync(new ArraySegment<byte>(bytes), WebSocketMessageType.Text, true, token); }
            finally { sendGate.Release(); }
        }

        public void Disconnect(string reason = "Disconnected")
        {
            IsReady = false;
            Status = reason;
            lifetime?.Cancel();
            socket?.Abort();
            socket?.Dispose();
            socket = null;
            lifetime?.Dispose();
            lifetime = null;
            while (incoming.TryDequeue(out _)) { }
            foreach (var completion in pending.Values) completion.TrySetException(new IOException(reason));
            pending.Clear();
            Disconnected?.Invoke();
        }
        private void OnDisable() => Disconnect();
    }
}
