using System;
using System.IO;
using System.Globalization;
using System.Text;
using HoloSync;
using UnityEditor;
using UnityEngine;

/// <summary>Pure sample/registration/clock-request behavior checks; no device, network or player loop.</summary>
public static class CoreSafetyCheck
{
    [Serializable] private sealed class ClockWireSample { public double device_send; }
    private static void Require(bool condition, string reason)
    { if (!condition) throw new Exception(reason); }
    private static TimestampedTrackingPose Sample(double query = 10, double pose = 9.95)
    {
        return new TimestampedTrackingPose { pose = Pose.identity, queryTimeSeconds = query,
            poseTimeSeconds = pose, poseFrameId = "native_head", timeSource = "test_monotonic_target",
            timeSemantics = "target_time" };
    }
    private static void Reject(TrackingSampleHealth health, TimestampedTrackingPose sample, string reason)
    { Require(!health.Observe(sample, true, "native_head", 10), reason); }

    public static string Run()
    {
        var health = new TrackingSampleHealth();
        Require(health.Observe(Sample(), true, "native_head", 10), "Valid historical target rejected");
        long revision = health.Revision;
        Require(health.Observe(Sample(10.02, 9.97), true, "native_head", 10.02), "Next valid sample rejected");
        Require(health.Revision == revision, "Ordinary pose updates changed tracking revision");
        Require(!health.Refresh(10.23), "Pose timestamp expiry was refreshed by query time");
        Require(health.Revision > revision, "Expiry did not invalidate in-flight context");
        var duplicate = new TrackingSampleHealth();
        Require(duplicate.Observe(Sample(), true, "native_head", 10), "Initial duplicate fixture rejected");
        Require(duplicate.Observe(Sample(), true, "native_head", 10.1), "Fresh duplicate is unavailable");
        Require(!duplicate.Refresh(10.21), "Duplicate sample falsely refreshed capture freshness");
        var backwards = new TrackingSampleHealth();
        backwards.Observe(Sample(), true, "native_head", 10);
        Require(!backwards.Observe(Sample(9.99, 9.94), true, "native_head", 10), "Backward timestamps accepted");
        Require(!backwards.Observe(Sample(10.01, 9.94), true, "native_head", 10.01), "Backward pose accepted with newer query");
        var s = Sample(); s.pose.position = new Vector3(float.NaN, 0, 0);
        Reject(new TrackingSampleHealth(), s, "NaN pose accepted");
        s = Sample(); s.pose.rotation = new Quaternion(0, 0, 0, 0);
        Reject(new TrackingSampleHealth(), s, "Zero quaternion accepted");
        s = Sample(); s.poseFrameId = "other_head";
        Reject(new TrackingSampleHealth(), s, "Wrong pose frame accepted");
        s = Sample(); s.timeSemantics = "arrival_time";
        Reject(new TrackingSampleHealth(), s, "Unspecified capture semantics accepted");
        s = Sample(); s.poseTimeSeconds = double.NaN;
        Reject(new TrackingSampleHealth(), s, "NaN clock accepted");
        Reject(new TrackingSampleHealth(), Sample(10.01, 9.95), "Future query accepted");
        Reject(new TrackingSampleHealth(), Sample(10, 10.01), "Future pose accepted");
        s = Sample(); s.trackingOriginUnreliable = true;
        Reject(new TrackingSampleHealth(), s, "Unreliable origin accepted");
        s = Sample(10, 10); s.timeSemantics = "query_time_only";
        Require(new TrackingSampleHealth().Observe(s, true, "native_head", 10), "Explicit query-time sample rejected");
        s.poseTimeSeconds = 9.95;
        Reject(new TrackingSampleHealth(), s, "Query-only sample relabeled target time");
        var paused = new TrackingSampleHealth(); paused.Observe(Sample(), true, "native_head", 10);
        long beforePause = paused.Revision;
        paused.Invalidate("Application paused", true);
        Require(!paused.Refresh(10) && paused.Revision > beforePause, "Pause did not invalidate health immediately");
        paused.Invalidate("New world", true);
        Require(paused.Observe(Sample(1, .95), true, "native_head", 1), "Explicit new clock context did not reset watermarks");
        var dropout = new TrackingSampleHealth(); dropout.Observe(Sample(), true, "native_head", 10);
        Require(!dropout.Observe(Sample(), false, "native_head", 10.01), "Tracking loss did not immediately fail");

        var document = new RegistrationDocument { schema_version = 1, units = "m", frame_id = "ots_world",
            device_id = "device", local_world_id = "world", source = "calibrated", quality_status = "accepted",
            calibration_id = "test", pose_frame_id = "native_head", expires_unix_seconds = 20,
            global_from_local = new RegistrationPose { position = new float[] { 0, 0, 0 }, rotation = new float[] { 0, 0, 0, 1 } } };
        document.Validate("device", "world", 10, false, "native_head");
        foreach (string expected in new string[] { null, "", "unity_center_eye" })
        {
            bool rejected = false;
            try { document.Validate("device", "world", 10, false, expected); }
            catch (FormatException) { rejected = true; }
            Require(rejected, "Calibrated registration accepted unknown/wrong active frame");
        }
        document.source = "synthetic";
        document.Validate("device", "world", 10, true);

        var requests = new TelemetryClockRequests();
        var clockAudit = new StringBuilder();
        foreach (double sampled in new double[] { .12345678901234567, 1234567.8901234567,
                     System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency })
        {
            double canonical = TelemetryClockSerialization.Canonicalize(sampled, out double quantization);
            Require(quantization == canonical-sampled, "Clock quantization audit differs from actual conversion");
            Require(TelemetryClockSerialization.Canonicalize(canonical, out double repeatedQuantization) == canonical &&
                repeatedQuantization == 0, "Canonical clock normalization is not idempotent");
            var wire = new ClockWireSample { device_send = canonical };
            for (int repeat = 0; repeat < 5; repeat++)
            {
                wire = JsonUtility.FromJson<ClockWireSample>(JsonUtility.ToJson(wire));
                Require(wire.device_send == canonical, "Canonical timestamp changed during repeated JSON roundtrip");
            }
            // Exercise both real wire DTOs, including the result envelope that
            // is serialized a second time on its way back to the collector.
            foreach (string envelope in new string[] { "SyncRequest", "SyncResult" })
            {
                Type type = typeof(PoseTelemetryReporter).GetNestedType(envelope, System.Reflection.BindingFlags.NonPublic);
                object value = Activator.CreateInstance(type, true);
                type.GetField("device_send").SetValue(value, canonical);
                object decoded = JsonUtility.FromJson(JsonUtility.ToJson(value), type);
                Require((double)type.GetField("device_send").GetValue(decoded) == canonical,
                    envelope + " changed the canonical clock timestamp");
            }
            requests.Add("roundtrip", "device", "session", "world", canonical, sampled);
            if (sampled != canonical)
                Require(!requests.TryConsume("roundtrip", sampled, 100, 100.001, sampled+.02,
                    "device", "session", "world", out _), "Original unquantized time bypassed strict wire echo matching");
            Require(requests.TryConsume("roundtrip", wire.device_send, 100, 100.001, sampled+.02,
                "device", "session", "world", out var echoed) && echoed.DeviceSend == canonical &&
                echoed.SampledDeviceSend == sampled && echoed.QuantizationSeconds == quantization,
                "Serialized timestamp failed exact original-request echo validation");
            Require(!requests.TryConsume("roundtrip", canonical, 100, 100.001, sampled+.03,
                "device", "session", "world", out _), "Canonical clock reply was consumed twice");
            clockAudit.AppendLine("clock sampled=" + sampled.ToString("R", CultureInfo.InvariantCulture) +
                " wire=" + canonical.ToString("R", CultureInfo.InvariantCulture) +
                " quantization_seconds=" + quantization.ToString("R", CultureInfo.InvariantCulture));
        }
        requests.Add("one", "device", "session", "world", 10);
        Require(!requests.TryConsume("other", 10, 100, 100.01, 10.03, "device", "session", "world", out _), "Unknown clock request accepted");
        Require(!requests.TryConsume("one", 10.01, 100, 100.01, 10.03, "device", "session", "world", out _), "Altered echoed timestamp accepted");
        Require(!requests.TryConsume("one", 10, 100, 99, 10.03, "device", "session", "world", out _), "Reversed host times accepted");
        Require(!requests.TryConsume("one", 10, 100, 100.01, 10.03, "device", "session", "new-world", out _), "Old reply relabeled into new world");
        Require(requests.TryConsume("one", 10, 100, 100.01, 10.03, "device", "session", "world", out var original)
            && original.WorldId == "world" && original.DeviceSend == 10, "Valid original-context clock reply rejected");
        Require(!requests.TryConsume("one", 10, 100, 100.01, 10.04, "device", "session", "world", out _), "Clock reply replay accepted");
        requests.Add("old", "device", "session", "world", 10);
        Require(!requests.TryConsume("old", 10, 100, 100.01, 16, "device", "session", "world", out _), "Expired request accepted");
        requests.Add("clear", "device", "session", "world", 20); requests.Clear();
        Require(!requests.TryConsume("clear", 20, 100, 100.01, 20.1, "device", "session", "world", out _), "Cleared-world reply accepted");
        return "PASS: local tracking validity/freshness/revision; explicit registration frame; one-use canonical wire clock context. No hardware or network validation.\n" + clockAudit;
    }

    public static void RunBatch()
    {
        string result;
        int code;
        try { result = Run(); code = 0; }
        catch (Exception error) { result = "FAIL: " + error; code = 1; }
        Directory.CreateDirectory("Artifacts");
        File.WriteAllText("Artifacts/core-safety-check.txt", result);
        Debug.Log(result);
        EditorApplication.Exit(code);
    }
}
