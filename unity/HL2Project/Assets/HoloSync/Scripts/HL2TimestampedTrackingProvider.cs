using System;
using System.Diagnostics;
using HoloSync;
using UnityEngine;
#if WINDOWS_UWP && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR
using Windows.Perception;
using Windows.Perception.Spatial;
#endif

namespace HoloSync.HL2
{
    /// <summary>Locate a native device frame at an explicit historical QPC target time in Unity's world.</summary>
    public sealed class HL2TimestampedTrackingProvider : MonoBehaviour, ITimestampedTrackingProvider
    {
        [Range(0.02f, 0.2f)] public float historySeconds = .05f;
        public string Detail { get; private set; } = "Native pose not sampled";

        public bool TryGetTimestampedPose(out TimestampedTrackingPose sample)
        {
            double query = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;
            double target = query - Mathf.Clamp(historySeconds, .02f, .2f);
            sample = new TimestampedTrackingPose { pose = Pose.identity,
                queryTimeSeconds = query, poseTimeSeconds = target,
                poseFrameId = "hl2_spatial_locator", timeSource = "hl2_perception_qpc_target",
                timeSemantics = "target_time" };
#if WINDOWS_UWP && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR
            try
            {
                // The native frame is neither the PV optical centre nor Unity's centre-eye frame.
                var world = Microsoft.MixedReality.OpenXR.PerceptionInterop.GetSceneCoordinateSystem(Pose.identity)
                    as SpatialCoordinateSystem;
                var locator = SpatialLocator.GetDefault();
                if (world == null || locator == null || locator.Locatability != SpatialLocatability.PositionalTrackingActive)
                { sample.trackingOriginUnreliable = true; Detail = "Native position tracking or Unity coordinate system unavailable"; return false; }
                var stamp = PerceptionTimestampHelper.FromSystemRelativeTargetTime(
                    TimeSpan.FromTicks((long)Math.Round(target * TimeSpan.TicksPerSecond)));
                var location = locator.TryLocateAtTimestamp(stamp, world);
                // A missing historical sample while tracking stays active is
                // invalid telemetry, but does not by itself prove W changed.
                if (location == null) { Detail = "Native pose unavailable at target time"; return false; }
                var p = location.Position;
                var q = location.Orientation;
                sample.pose = new Pose(SpatialConversion.ProtocolPosition(new Vector3(p.X, p.Y, p.Z)),
                    SpatialConversion.ProtocolRotation(new Quaternion(q.X, q.Y, q.Z, q.W)).normalized);
                Detail = "Native QPC pose: hl2_spatial_locator";
                return true;
            }
            catch (Exception ex) { Detail = "Native pose failed: " + ex.Message; return false; }
#else
            Detail = "Native timestamped pose requires UWP WinRT player";
            return false;
#endif
        }
    }
}
