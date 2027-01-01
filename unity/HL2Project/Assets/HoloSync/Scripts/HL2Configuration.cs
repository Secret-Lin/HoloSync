using System;
using System.IO;
using UnityEngine;

namespace HoloSync.HL2
{
    [Serializable] public sealed class HL2Configuration
    {
        public string serverUri = "ws://pc.example.invalid:8765";
        public string deviceId = "";
        public string poseCollectorHost = "pc.example.invalid";
        public int poseCollectorPort = 42123;
        public bool enablePoseTelemetry = true;
        // World selection belongs to PC world_context, not per-device settings.
        // JsonUtility ignores a legacy spatialReferenceMode field in LocalState.
        public bool connectOnStart = true;
        public bool enableSensors = false, enableResearchMode = false, enablePV = false, enableSpatialInput = false;
        public static HL2Configuration Load()
        {
            string path = Path.Combine(Application.streamingAssetsPath, "holosync.json");
            // Optional per-device override persists between app launches.
            string userPath = Path.Combine(Application.persistentDataPath, "holosync.json");
            try
            {
                var result = new HL2Configuration();
                if (File.Exists(path)) JsonUtility.FromJsonOverwrite(File.ReadAllText(path), result);
                if (File.Exists(userPath)) JsonUtility.FromJsonOverwrite(File.ReadAllText(userPath), result);
                DeviceEndpointOverride.Validate(result.serverUri, result.poseCollectorHost, result.poseCollectorPort);
                return result;
            }
            catch (Exception ex)
            {
                Debug.LogError("[HoloSync] Correct holosync.json before connecting: " + ex.Message);
                return new HL2Configuration { serverUri = "", enableSensors = false,
                    enablePoseTelemetry = false, connectOnStart = false };
            }
        }
    }
}
