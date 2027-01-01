using System;
using HoloSync;
using UnityEngine;

namespace HoloSync.HL2
{
    /// <summary>Explicit RH workcell -> RH OTS bridge; separate from device registration.</summary>
    [Serializable] public sealed class WorkcellBridgeDocument
    {
        public int schema_version;
        public string source_frame, target_frame, units, source, quality_status, calibration_id, color_sort_session_id;
        public double expires_unix_seconds;
        public RegistrationPose ots_from_workcell;

        public Pose Validate(string session, double now)
        {
            if (schema_version != 1 || source_frame != "workcell_z_up" || target_frame != "ots_world" || units != "m")
                throw new FormatException("workcell-to-OTS frame / units invalid");
            if (source != "calibrated" || quality_status != "accepted" || string.IsNullOrWhiteSpace(calibration_id))
                throw new FormatException("measured workcell alignment required");
            if (string.IsNullOrWhiteSpace(session) || color_sort_session_id != session)
                throw new FormatException("workcell alignment belongs to another task session");
            if (!Finite(now) || !Finite(expires_unix_seconds) || expires_unix_seconds <= now)
                throw new FormatException("workcell alignment expired");
            var p = ots_from_workcell?.position; var q = ots_from_workcell?.rotation;
            if (!ValidPoint(p) || q == null || q.Length != 4) throw new FormatException("workcell transform dimensions / position invalid");
            float norm = 0;
            foreach (float value in q) { if (!Finite(value)) throw new FormatException("workcell rotation nonfinite"); norm += value * value; }
            if (Mathf.Abs(Mathf.Sqrt(norm) - 1) > .001f) throw new FormatException("workcell rotation must be unit xyzw");
            // Both input and output bases are reflected, as for device registration.
            return new Pose(SpatialConversion.ProtocolPosition(new Vector3(p[0], p[1], p[2])),
                SpatialConversion.ProtocolRotation(new Quaternion(q[0], q[1], q[2], q[3])).normalized);
        }

        public static bool ValidPoint(float[] point)
        {
            if (point == null || point.Length != 3) return false;
            foreach (float value in point) if (!Finite(value) || Mathf.Abs(value) > 20) return false;
            return true;
        }
        public static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

        public static Pose Locate(Pose otsFromUnityWorld, Pose otsFromWorkcellUnityBasis, float[] point)
        {
            if (!ValidPoint(point)) throw new FormatException("track center invalid");
            var worldFromWorkcell = SpatialConversion.Compose(SpatialConversion.Inverse(otsFromUnityWorld), otsFromWorkcellUnityBasis);
            Vector3 center = worldFromWorkcell.position + worldFromWorkcell.rotation *
                SpatialConversion.ProtocolPosition(new Vector3(point[0], point[1], point[2]));
            // The marker's +Y is workcell +Z (reflected to -Z); its +Z is
            // workcell +Y. This is a proper Unity rotation, not a Y/Z swap.
            Quaternion frame = worldFromWorkcell.rotation * Quaternion.LookRotation(Vector3.up, Vector3.back);
            return new Pose(center, frame);
        }
    }
}
