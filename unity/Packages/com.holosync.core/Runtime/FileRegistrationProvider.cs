using System;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;
using System.Collections;

namespace HoloSync
{
    [Serializable] public sealed class RegistrationPose { public float[] position; public float[] rotation; }
    [Serializable] public sealed class RegistrationDocument
    {
        public int schema_version;
        public string units, frame_id, device_id, local_world_id, source;
        public string quality_status, calibration_id, pose_frame_id;
        public double expires_unix_seconds;
        public RegistrationPose global_from_local;

        public Pose Validate(string device, string world, double now, bool allowSynthetic, string expectedPoseFrameId = null)
        {
            if (schema_version != 1 || units != "m" || frame_id != "ots_world") throw new FormatException("Unsupported registration schema/frame/units");
            if (device_id != device || local_world_id != world) throw new FormatException("Registration device/world mismatch");
            if (source != "calibrated" && source != "synthetic") throw new FormatException("Explicit registration source required");
            if (source == "synthetic" && !allowSynthetic) throw new FormatException("Synthetic registration is disabled");
            if (source == "calibrated" && (quality_status != "accepted" || string.IsNullOrEmpty(calibration_id) || string.IsNullOrEmpty(pose_frame_id)))
                throw new FormatException("Registration quality/provenance missing or rejected; re-calibrate");
            if (source == "calibrated" && (string.IsNullOrWhiteSpace(expectedPoseFrameId) || pose_frame_id != expectedPoseFrameId))
                throw new FormatException("Registration pose frame differs from the active tracking adapter");
            if (double.IsNaN(expires_unix_seconds) || double.IsInfinity(expires_unix_seconds) ||
                (source == "calibrated" && expires_unix_seconds <= now)) throw new FormatException("Calibration expired");
            var p = global_from_local?.position; var q = global_from_local?.rotation;
            if (p == null || q == null || p.Length != 3 || q.Length != 4) throw new FormatException("Invalid pose dimensions");
            foreach (float x in p) if (float.IsNaN(x) || float.IsInfinity(x)) throw new FormatException("Nonfinite position");
            float norm = 0;
            foreach (float x in q) { if (float.IsNaN(x) || float.IsInfinity(x)) throw new FormatException("Nonfinite rotation"); norm += x*x; }
            if (Mathf.Abs(Mathf.Sqrt(norm)-1) > .001f) throw new FormatException("Unit quaternion required");
            return new Pose(SpatialConversion.ProtocolPosition(new Vector3(p[0],p[1],p[2])),
                SpatialConversion.ProtocolRotation(new Quaternion(q[0],q[1],q[2],q[3]).normalized));
        }
    }

    public sealed class FileRegistrationProvider : MonoBehaviour, IRegistrationProvider
    {
        public string fileName = "registration.json", expectedDeviceId = "hl2", expectedWorldId = "demo-world";
        public string expectedPoseFrameId;
        public bool allowSynthetic = true;
        public bool reloadWhenFileChanges = true;
        public RegistrationStatus Status { get; private set; } = RegistrationStatus.Unregistered;
        public Pose GlobalFromLocal { get; private set; } = Pose.identity;
        public string Detail { get; private set; } = "Loading registration";
        public long Revision { get; private set; }
        private RegistrationDocument document;
        private int generation;
        private float nextFileCheck;
        private string loadedContent;
        private static double Now => (DateTime.UtcNow-new DateTime(1970,1,1)).TotalSeconds;
        private void Start() => Reload();
        public void ConfigureIdentity(string deviceId, string worldId, string poseFrameId = null)
        {
            expectedDeviceId = deviceId;
            expectedWorldId = worldId;
            expectedPoseFrameId = poseFrameId;
            Reload();
        }
        public void Invalidate(string reason)
        {
            generation++; Revision++;
            Status = RegistrationStatus.Invalid; GlobalFromLocal = Pose.identity; Detail = reason;
        }
        public void Reload() { Invalidate("Loading registration"); StartCoroutine(Load(generation)); }
        private IEnumerator Load(int version)
        {
            string json = null, failure = null;
            string path = Path.Combine(Application.persistentDataPath, fileName);
            if (!File.Exists(path)) path = Path.Combine(Application.streamingAssetsPath, fileName);
            if (path.Contains("://"))
            {
                using (var request = UnityWebRequest.Get(path))
                {
                    yield return request.SendWebRequest();
                    if (request.result != UnityWebRequest.Result.Success) failure = request.error;
                    else json = request.downloadHandler.text;
                }
            }
            else { try { json = File.ReadAllText(path); } catch (Exception ex) { failure = ex.Message; } }
            if (version != generation) yield break;
            try
            {
                if (failure != null) throw new IOException(failure);
                loadedContent = json;
                document = JsonUtility.FromJson<RegistrationDocument>(json);
                GlobalFromLocal = document.Validate(expectedDeviceId, expectedWorldId, Now, allowSynthetic, expectedPoseFrameId);
                Detail = document.source == "synthetic" ? "SYNTHETIC registration (not calibrated)" : "FIT accepted; spatial accuracy unverified";
                Status = RegistrationStatus.Valid;
                Revision++;
            }
            catch (Exception ex) { Invalidate(ex.Message); Debug.LogWarning("[HoloSync] " + Detail); }
        }
        private void Update()
        {
            if (Status == RegistrationStatus.Valid && document.source == "calibrated" && document.expires_unix_seconds <= Now)
                Invalidate("Calibration expired; reload a valid registration");
            if (!reloadWhenFileChanges || Time.unscaledTime < nextFileCheck) return;
            nextFileCheck = Time.unscaledTime + 1f;
            string localPath = Path.Combine(Application.persistentDataPath, fileName);
            try
            {
                if (File.Exists(localPath))
                {
                    string content = File.ReadAllText(localPath);
                    if (content != loadedContent) Reload();
                }
            }
            catch (IOException) { }
        }
        private void OnApplicationPause(bool paused)
        {
            if (paused && document != null && document.source == "calibrated") Invalidate("App paused; verify local world and reload registration");
        }
    }
}
