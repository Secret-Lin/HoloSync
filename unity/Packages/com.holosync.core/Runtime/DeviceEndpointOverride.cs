using System;
using System.IO;
using UnityEngine;

namespace HoloSync
{
    /// <summary>Optional per-device address override. Missing fields retain the supplied defaults.</summary>
    [Serializable]
    public sealed class DeviceEndpointOverride
    {
        public string serverUri;
        public string poseCollectorHost;
        public int poseCollectorPort = 42123;

        public static DeviceEndpointOverride Load(string path, string server, string collector, int port)
        {
            var result = new DeviceEndpointOverride {
                serverUri = server, poseCollectorHost = collector, poseCollectorPort = port
            };
            if (File.Exists(path))
            {
                string json = File.ReadAllText(path).Trim();
                if (!json.StartsWith("{", StringComparison.Ordinal) || !json.EndsWith("}", StringComparison.Ordinal))
                    throw new InvalidDataException("holosync.json must be a JSON object");
                JsonUtility.FromJsonOverwrite(json, result);
            }
            Validate(result.serverUri, result.poseCollectorHost, result.poseCollectorPort);
            return result;
        }

        public static void Validate(string server, string collector, int port)
        {
            if (!Uri.TryCreate(server, UriKind.Absolute, out var endpoint) ||
                (endpoint.Scheme != "ws" && endpoint.Scheme != "wss") ||
                !string.IsNullOrEmpty(endpoint.UserInfo) || !string.IsNullOrEmpty(endpoint.Fragment) ||
                !string.IsNullOrEmpty(endpoint.Query) || endpoint.AbsolutePath != "/")
                throw new InvalidDataException("serverUri must be ws(s)://PC-address:port");
            if (string.IsNullOrWhiteSpace(collector) || collector != collector.Trim() ||
                Uri.CheckHostName(collector) == UriHostNameType.Unknown || port < 1 || port > 65535)
                throw new InvalidDataException("Invalid poseCollectorHost or poseCollectorPort");
            if (!Application.isEditor && (endpoint.IsLoopback || collector == "127.0.0.1" || collector == "::1" ||
                string.Equals(collector, "localhost", StringComparison.OrdinalIgnoreCase)))
                throw new InvalidDataException("Use the PC LAN address; loopback points to this headset");
        }
    }
}
