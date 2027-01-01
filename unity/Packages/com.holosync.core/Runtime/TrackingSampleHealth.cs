using System;
using UnityEngine;

namespace HoloSync
{
    /// <summary>
    /// Local sample eligibility for application operations, not a spatial accuracy
    /// estimate or a sensor latency guarantee. All times use one monotonic clock.
    /// </summary>
    public sealed class TrackingSampleHealth
    {
        public const double DefaultMaximumAgeSeconds = .250;
        private const double TimeTolerance = .000001;
        private readonly double maximumAge;
        private double lastQuery = double.NegativeInfinity, lastPose = double.NegativeInfinity;
        private string frame, semantics, source;
        public bool IsReady { get; private set; }
        public string Detail { get; private set; } = "Tracking not sampled";
        public long Revision { get; private set; }

        public TrackingSampleHealth(double maximumAgeSeconds = DefaultMaximumAgeSeconds)
        {
            if (!Finite(maximumAgeSeconds) || maximumAgeSeconds <= 0) throw new ArgumentOutOfRangeException(nameof(maximumAgeSeconds));
            maximumAge = maximumAgeSeconds;
        }

        public static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
        private void Set(bool ready, string detail)
        {
            if (IsReady != ready || Detail != detail) Revision++;
            IsReady = ready; Detail = detail;
        }

        public void Invalidate(string reason, bool resetContext = false)
        {
            if (resetContext)
            {
                lastQuery = lastPose = double.NegativeInfinity;
                frame = semantics = source = null;
                // Even two successive context changes must cancel in-flight work.
                Revision++;
            }
            Set(false, reason);
        }

        public bool Refresh(double now)
        {
            if (!Finite(now)) Set(false, "Invalid local tracking clock");
            else if (IsReady && (now < lastQuery - TimeTolerance || now < lastPose - TimeTolerance))
                Set(false, "Tracking sample is in the future");
            else if (IsReady && (now - lastQuery > maximumAge || now - lastPose > maximumAge))
                Set(false, "Tracking sample expired (application freshness gate)");
            return IsReady;
        }

        public bool Observe(TimestampedTrackingPose sample, bool tracked, string expectedPoseFrameId, double now)
        {
            string failure = null;
            if (!tracked) failure = "Tracking sample unavailable";
            else if (sample.trackingOriginUnreliable) failure = "Tracking origin unreliable";
            else if (string.IsNullOrWhiteSpace(expectedPoseFrameId) || sample.poseFrameId != expectedPoseFrameId)
                failure = "Tracking pose frame mismatch";
            else if (string.IsNullOrWhiteSpace(sample.timeSource) ||
                     (sample.timeSemantics != "query_time_only" && sample.timeSemantics != "target_time" && sample.timeSemantics != "sensor_time"))
                failure = "Unknown tracking time semantics";
            else if (!Finite(now) || !Finite(sample.queryTimeSeconds) || !Finite(sample.poseTimeSeconds) ||
                     sample.queryTimeSeconds < 0 || sample.poseTimeSeconds < 0)
                failure = "Nonfinite or negative tracking time";
            else if (sample.poseTimeSeconds > sample.queryTimeSeconds + TimeTolerance || sample.queryTimeSeconds > now + TimeTolerance)
                failure = "Tracking sample is in the future";
            else if (sample.timeSemantics == "query_time_only" && Math.Abs(sample.queryTimeSeconds - sample.poseTimeSeconds) > TimeTolerance)
                failure = "Query-only pose time differs from query time";
            else if (now - sample.queryTimeSeconds > maximumAge || now - sample.poseTimeSeconds > maximumAge)
                failure = "Tracking sample expired (application freshness gate)";
            var p = sample.pose.position; var q = sample.pose.rotation;
            double norm = (double)q.x*q.x + (double)q.y*q.y + (double)q.z*q.z + (double)q.w*q.w;
            if (failure == null && (!Finite(p.x) || !Finite(p.y) || !Finite(p.z) || !Finite(norm) || Math.Abs(Math.Sqrt(norm)-1) > .001))
                failure = "Invalid tracking pose or quaternion";
            if (failure != null) { Set(false, failure); return false; }

            if (frame != null && (frame != sample.poseFrameId || semantics != sample.timeSemantics || source != sample.timeSource))
            {
                // A caller must explicitly acknowledge a changed clock/frame context.
                Set(false, "Tracking sample context changed; reset required");
                return false;
            }
            if (sample.queryTimeSeconds < lastQuery || sample.poseTimeSeconds < lastPose)
            { Set(false, "Tracking sample time moved backwards"); return false; }
            frame = sample.poseFrameId; semantics = sample.timeSemantics; source = sample.timeSource;
            lastQuery = sample.queryTimeSeconds; lastPose = sample.poseTimeSeconds;
            Set(true, "Tracking sample valid: " + frame + " / " + semantics);
            return true;
        }
    }
}
