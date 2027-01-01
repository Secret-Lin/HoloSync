using System;

namespace HoloSync
{
    [Serializable] public sealed class ColorSortCounts
    {
        public int red, green, blue;
        public override string ToString() => "R " + red + " / 2    G " + green + " / 3    B " + blue + " / 4";
    }
    [Serializable] public sealed class ColorSortTrack
    {
        public string object_id, color, status;
        public float[] position;
        public float[] world_position;
        public double last_seen, observation_age_s;
        public float quality;
    }
    [Serializable] public sealed class ColorSortOperation
    {
        public string operation_id, actor, color, status, reason;
        public double started_at_s, deadline_s;
    }
    [Serializable] public sealed class ColorSortFusionAudit
    {
        public double scene_max_age_s;
        public long consumed_cohorts;
    }
    [Serializable] public sealed class ColorSortSnapshot
    {
        public int protocol_version;
        public string type, color_sort_session_id, frame_id;
        public string task_mode, observation_method, camera_ingress;
        public bool placement_configured;
        public ColorSortWorldContext world_context;
        public long revision;
        public double observed_at_s, scene_age_s;
        public bool scene_fresh, complete;
        public ColorSortCounts progress, goal;
        public ColorSortTrack[] tracks;
        public ColorSortOperation[] operations;
        public ColorSortFusionAudit fusion_audit;
        // Replays can start at capture time zero, even when the frame contains no tracks.
        public bool HasObservation => observed_at_s != 0 || scene_fresh ||
            (fusion_audit != null && fusion_audit.consumed_cohorts > 0);
    }

    [Serializable] public sealed class ColorSortWorldContext
    {
        public string mode, frame_id, device_id, local_world_id, units, coordinate_convention, calibration_id;
        public long sensor_world_revision;
        public bool tracking_valid, transform_available;
    }

    /// <summary>Pure receiver health: repeated rendering never rejuvenates an observation.</summary>
    public sealed class ColorSortState
    {
        public ColorSortSnapshot Snapshot { get; private set; }
        public double ReceivedAt { get; private set; }
        public int Generation { get; private set; }
        private double observedAgeAtReceipt;

        public bool Accept(ColorSortSnapshot value, double now)
        {
            if (value == null || value.protocol_version != 1 || value.type != "color_sort_snapshot" ||
                string.IsNullOrEmpty(value.color_sort_session_id) || string.IsNullOrEmpty(value.frame_id) ||
                !Finite(now) || !Finite(value.scene_age_s) || value.scene_age_s < 0 || !Finite(value.observed_at_s) ||
                value.progress == null || value.goal == null || value.tracks == null || value.operations == null)
                return false;
            bool sameSession = Snapshot != null && Snapshot.color_sort_session_id == value.color_sort_session_id;
            if (sameSession && (value.revision < Snapshot.revision || value.observed_at_s < Snapshot.observed_at_s)) return false;
            // Repeated network packets for one capture cannot reduce its age.
            // This also closes the case where a queued old heartbeat arrives late.
            observedAgeAtReceipt = sameSession && Snapshot.HasObservation && value.observed_at_s == Snapshot.observed_at_s ?
                Math.Max(Age(now), value.scene_age_s) : value.scene_age_s;
            if (Snapshot == null || Snapshot.color_sort_session_id != value.color_sort_session_id) Generation++;
            Snapshot = value; ReceivedAt = now;
            return true;
        }
        public double Age(double now) => Snapshot == null ? double.PositiveInfinity :
            observedAgeAtReceipt + Math.Max(0, now - ReceivedAt);
        public bool Fresh(double now, double maximumSilence = 1.0)
        {
            if (Snapshot == null || !Snapshot.scene_fresh || !Finite(now) || now < ReceivedAt || now - ReceivedAt > maximumSilence)
                return false;
            double limit = Snapshot.fusion_audit != null ? Snapshot.fusion_audit.scene_max_age_s : 0;
            // Freshness without an explicit backend observation deadline is not evidence.
            return Finite(limit) && limit > 0 && Age(now) <= limit;
        }
        public void Clear() { Snapshot = null; ReceivedAt = observedAgeAtReceipt = 0; Generation++; }
        private static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
    }
}
