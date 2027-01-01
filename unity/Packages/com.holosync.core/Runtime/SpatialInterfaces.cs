using UnityEngine;

namespace HoloSync
{
    public enum RegistrationStatus { Unregistered, Valid, Degraded, Invalid }

    public interface ITrackingProvider
    {
        bool TryGetLocalPose(out Pose pose, out double captureTimeSeconds);
    }

    public struct TimestampedTrackingPose
    {
        public Pose pose;
        public double poseTimeSeconds, queryTimeSeconds;
        public string poseFrameId, timeSource, timeSemantics;
        public bool trackingOriginUnreliable;
    }

    // SDK-specific sampling stays in device adapters, outside the shared core.
    public interface ITimestampedTrackingProvider
    {
        bool TryGetTimestampedPose(out TimestampedTrackingPose sample);
    }

    public struct SensorWorldBinding
    {
        public string worldId;
        public long revision;
        public double boundDeviceTimeSeconds;
        public bool ready;
    }

    // Device adapters certify which local world their native sensor poses use.
    // No native SDK dependency is introduced into the shared telemetry layer.
    public interface ISensorWorldContextProvider
    {
        SensorWorldBinding SensorWorld { get; }
    }

    public interface IRegistrationProvider
    {
        RegistrationStatus Status { get; }
        // T_O_W after BOTH frames have been converted to Unity axis conventions.
        Pose GlobalFromLocal { get; }
    }

    public static class SpatialConversion
    {
        // Protocol: right-handed X right, Y up, Z backward; Unity: Z forward.
        public static Vector3 ProtocolPosition(Vector3 p) => new Vector3(p.x, p.y, -p.z);
        public static Quaternion ProtocolRotation(Quaternion q) => new Quaternion(-q.x, -q.y, q.z, q.w);

        public static Pose Compose(Pose a, Pose b) =>
            new Pose(a.position + a.rotation * b.position, a.rotation * b.rotation);

        public static Pose Inverse(Pose pose)
        {
            Quaternion inverse = Quaternion.Inverse(pose.rotation);
            return new Pose(inverse * -pose.position, inverse);
        }
    }
}
