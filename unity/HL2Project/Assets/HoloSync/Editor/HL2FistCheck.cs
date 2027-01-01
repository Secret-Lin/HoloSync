using System;
using System.IO;
using HoloSync.HL2;
using UnityEditor;
using UnityEngine;

namespace HoloSync.HL2.Editor
{
    /// <summary>Deterministic gesture geometry and timing checks, without a device.</summary>
    public static class HL2FistCheck
    {
        private static int checks;
        private static void Require(bool value, string reason)
        { checks++; if (!value) throw new Exception(reason); }
        private static Vector3[] Fingers(bool closed)
        {
            var points = new Vector3[16];
            for (int i = 0; i < 4; i++)
            {
                float x = -.025f + i * .017f;
                points[4*i] = new Vector3(x, .03f, 0);
                points[4*i+1] = new Vector3(x, .055f, 0);
                points[4*i+2] = closed ? new Vector3(x, .055f, -.02f) : new Vector3(x, .075f, 0);
                points[4*i+3] = closed ? new Vector3(x, .03f, -.02f) : new Vector3(x, .095f, 0);
            }
            return points;
        }
        private static readonly HL2FistGeometry.Observation Open = new HL2FistGeometry.Observation(true, true, false, false);
        private static readonly HL2FistGeometry.Observation Closed = new HL2FistGeometry.Observation(true, false, true, true);
        private static readonly HL2FistGeometry.Observation Partial = new HL2FistGeometry.Observation(true, false, false, true);
        private static void Arm(HL2FistToggleGate gate, double start = 0)
        {
            for (int i = 0; i <= 6; i++) Require(!gate.Observe(Open, start + i * .05), "Open hand emitted toggle");
            Require(gate.Armed, "Sustained open hand did not arm");
        }
        public static string Run()
        {
            checks = 0;
            var open = HL2FistGeometry.Classify(Vector3.zero, Fingers(false));
            Require(open.Valid && open.Open && !open.Closed && !open.Candidate, "Open geometry misclassified");
            var closed = HL2FistGeometry.Classify(Vector3.zero, Fingers(true));
            Require(closed.Valid && closed.Closed && closed.Candidate && !closed.Open, "Fist geometry misclassified");
            var pinch = Fingers(false);
            Array.Copy(Fingers(true), 0, pinch, 0, 4); // Index bent, the other fingers remain extended.
            var pinchState = HL2FistGeometry.Classify(Vector3.zero, pinch);
            Require(pinchState.Valid && !pinchState.Closed && !pinchState.Candidate, "Ordinary one-finger pinch became fist");
            var transform = Quaternion.Euler(21, 98, -31); var origin = new Vector3(2, .7f, -1);
            var rotated = Fingers(true);
            for (int i = 0; i < rotated.Length; i++) rotated[i] = origin + transform * rotated[i] * 1.2f;
            Require(HL2FistGeometry.Classify(origin, rotated).Closed, "World pose or moderate hand size changed fist evidence");
            var invalid = Fingers(true); invalid[6].x = float.NaN;
            Require(!HL2FistGeometry.Classify(Vector3.zero, invalid).Valid, "Nonfinite joints accepted");
            Require(!HL2FistGeometry.Classify(Vector3.zero, new Vector3[16]).Valid, "Degenerate joint chain accepted");
            Require(!HL2FistGeometry.Classify(Vector3.zero, new Vector3[15]).Valid, "Incomplete joint geometry accepted");
            Require(!HL2FistGeometry.Finite(new Quaternion(0, 0, 0, 0)), "Invalid pointer quaternion accepted");

            var gate = new HL2FistToggleGate();
            for (int i = 0; i < 30; i++) Require(!gate.Observe(Closed, i*.05), "Closed-at-start hand toggled before opening");
            Require(gate.InProgress, "Unarmed fist did not suppress conflicting pinch");
            gate.Reset(); Arm(gate);
            for (int i = 0; i < 7; i++) Require(!gate.Observe(Closed, .35+i*.05), "Fist toggle preceded the minimum hold");
            Require(gate.Observe(Closed, .75), "Sustained fist failed to toggle");
            for (int i = 0; i < 20; i++) Require(!gate.Observe(Closed, .8+i*.05), "Held fist toggled repeatedly");
            Require(gate.InProgress && !gate.Armed, "Held fist incorrectly rearmed");
            Require(!gate.Observe(Open, 1.8) && gate.InProgress, "A one-frame release ended fist debounce");
            for (int i = 0; i < 6; i++) gate.Observe(Open, 1.85+i*.05);
            Require(gate.Armed && !gate.InProgress, "Stable release did not rearm");
            int secondPulses = 0; for (int i = 0; i < 13; i++) if (gate.Observe(Closed, 2.15+i*.05)) secondPulses++;
            Require(secondPulses == 1, "Second deliberate fist did not produce exactly one toggle");

            gate.Reset(); Arm(gate);
            gate.Observe(Closed, .35); gate.Observe(Closed, .45);
            gate.Observe(Partial, .5);
            int early = 0; for (int i = 0; i < 7; i++) if (gate.Observe(Closed, .55+i*.05)) early++;
            Require(early == 0, "Interrupted fist accumulated non-continuous hold time");
            Require(gate.Observe(Closed, .95), "Recovered continuous fist did not toggle");
            gate.Reset(); Arm(gate);
            gate.Observe(Closed, .35); gate.Observe(default, .4);
            for (int i = 0; i < 20; i++) Require(!gate.Observe(Closed, .45+i*.05), "Tracking recovery with fist still closed toggled");
            Require(!gate.Armed, "Tracking loss retained armed state");
            gate.Reset(); Arm(gate); gate.Observe(Closed, .35);
            Require(!gate.Observe(Closed, 2) && !gate.Armed, "Long sample gap counted as observed fist hold");
            gate.Reset(); Arm(gate); gate.Observe(Closed, .35);
            Require(!gate.Observe(Closed, .1) && !gate.Armed, "Backward clock retained armed state");
            gate.Reset(); Arm(gate);
            Require(!gate.Observe(Closed, double.NaN) && !gate.Armed, "Nonfinite clock accepted");
            gate.Reset(); Arm(gate); gate.Observe(Closed, .35);
            for (int i = 0; i < 25; i++) Require(!gate.Observe(Closed, .35), "Repeated timestamp accrued hold time");
            return "PASS: " + checks + " gesture assertions; open-to-arm, 350 ms continuous four-finger close, single pulse, release debounce, ordinary pinch rejection, tracking/sample-gap/clock invalidation. Synthetic geometry; HL2 hand hardware not validated.";
        }

        public static void RunBatch()
        {
            string output = "Artifacts/HandInputCheck";
            string[] args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, "-holosyncHandCheckOutput");
            if (index >= 0 && index + 1 < args.Length) output = args[index + 1];
            Directory.CreateDirectory(output);
            try
            {
                string result = Run(); File.WriteAllText(Path.Combine(output, "hand-input-check.txt"), result);
                Debug.Log(result); EditorApplication.Exit(0);
            }
            catch (Exception ex)
            {
                File.WriteAllText(Path.Combine(output, "hand-input-check.txt"), "FAIL: " + ex);
                Debug.LogException(ex); EditorApplication.Exit(1);
            }
        }
    }
}
