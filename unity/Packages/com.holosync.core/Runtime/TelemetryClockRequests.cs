using System;
using System.Collections.Generic;

namespace HoloSync
{
    /// <summary>Bounded, one-use clock exchanges tied to their original local-world context.</summary>
    public sealed class TelemetryClockRequests
    {
        public sealed class Request
        {
            public readonly string DeviceId, SessionId, WorldId;
            public readonly double DeviceSend, SampledDeviceSend;
            public double QuantizationSeconds => DeviceSend - SampledDeviceSend;
            public Request(string device, string session, string world, double send, double sampled)
            { DeviceId = device; SessionId = session; WorldId = world; DeviceSend = send; SampledDeviceSend = sampled; }
        }
        private readonly object gate = new object();
        private readonly Dictionary<string, Request> requests = new Dictionary<string, Request>();
        private const double MaximumAgeSeconds = 5;
        public void Clear() { lock (gate) requests.Clear(); }
        private void Prune(double now)
        {
            var expired = new List<string>();
            foreach (var entry in requests)
                if (now < entry.Value.DeviceSend || now-entry.Value.DeviceSend > MaximumAgeSeconds) expired.Add(entry.Key);
            foreach (string key in expired) requests.Remove(key);
        }
        public void Add(string id, string device, string session, string world, double send, double? sampledDeviceSend = null)
        {
            double sampled = sampledDeviceSend ?? send;
            if (string.IsNullOrEmpty(id) || !TrackingSampleHealth.Finite(send) || !TrackingSampleHealth.Finite(sampled))
                throw new ArgumentException("Invalid clock request");
            lock (gate)
            {
                Prune(send);
                if (requests.Count >= 16) requests.Clear();
                requests[id] = new Request(device, session, world, send, sampled);
            }
        }
        public bool TryConsume(string id, double echoedSend, double hostReceive, double hostSend, double receive,
            string device, string session, string world, out Request request)
        {
            request = null;
            if (string.IsNullOrEmpty(id) || !TrackingSampleHealth.Finite(receive)) return false;
            lock (gate)
            {
                Prune(receive);
                if (!requests.TryGetValue(id, out var candidate)) return false;
                if (!TrackingSampleHealth.Finite(echoedSend) || echoedSend != candidate.DeviceSend ||
                    !TrackingSampleHealth.Finite(hostReceive) || !TrackingSampleHealth.Finite(hostSend) || hostSend < hostReceive ||
                    candidate.DeviceId != device || candidate.SessionId != session || candidate.WorldId != world) return false;
                requests.Remove(id);
                request = candidate;
                return true;
            }
        }
    }
}
