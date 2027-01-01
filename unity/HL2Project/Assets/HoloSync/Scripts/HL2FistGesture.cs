using System;
using UnityEngine;

namespace HoloSync.HL2
{
    /// <summary>Geometry-only four-finger curl evidence; no SDK select/grab inference.</summary>
    public static class HL2FistGeometry
    {
        public readonly struct Observation
        {
            public readonly bool Valid, Open, Closed, Candidate;
            public Observation(bool valid, bool open, bool closed, bool candidate)
            { Valid = valid; Open = open; Closed = closed; Candidate = candidate; }
        }

        // Four points per finger: proximal, intermediate, distal, tip. Four
        // fingers: index, middle, ring, little. Thumb is not needed for a fist.
        public static Observation Classify(Vector3 palm, Vector3[] points)
        {
            if (!Finite(palm) || points == null || points.Length != 16) return default;
            bool open = true, closed = true, candidate = true;
            for (int finger = 0; finger < 4; finger++)
            {
                int i = finger * 4;
                for (int j = 0; j < 4; j++) if (!Finite(points[i + j])) return default;
                float length = 0;
                for (int j = 0; j < 3; j++)
                {
                    float link = Vector3.Distance(points[i + j], points[i + j + 1]);
                    if (link < .004f || link > .065f) return default;
                    length += link;
                }
                if (length < .025f || length > .14f) return default;
                float reach = Vector3.Distance(points[i], points[i + 3]) / length;
                float basePalm = Vector3.Distance(points[i], palm);
                float tipPalm = Vector3.Distance(points[i + 3], palm);
                if (basePalm > .12f || tipPalm > .24f) return default;
                // The ratio is insensitive to rigid world transforms and hand
                // size. Palm proximity rejects a finger bent away from the hand.
                closed &= reach <= .68f && tipPalm <= basePalm + .35f * length;
                candidate &= reach <= .86f && tipPalm <= basePalm + .60f * length;
                open &= reach >= .90f && tipPalm >= basePalm + .50f * length;
            }
            return new Observation(true, open, closed, candidate);
        }

        public static bool Finite(Vector3 p) => Finite(p.x) && Finite(p.y) && Finite(p.z);
        public static bool Finite(Quaternion q) => Finite(q.x) && Finite(q.y) && Finite(q.z) && Finite(q.w) &&
            q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w > .5f &&
            q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w < 1.5f;
        private static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
    }

    /// <summary>Open-to-arm, sustained-close toggle. A held fist emits one pulse.</summary>
    public sealed class HL2FistToggleGate
    {
        public const double OpenHoldSeconds = .20, FistHoldSeconds = .35, MaximumSampleGapSeconds = .15;
        public bool Armed { get; private set; }
        public bool InProgress { get; private set; }
        private bool waitingForOpen;
        private double lastTime = double.NaN, openSince = double.NaN, closedSince = double.NaN;

        public void Reset()
        {
            Armed = InProgress = waitingForOpen = false;
            lastTime = openSince = closedSince = double.NaN;
        }

        public bool Observe(HL2FistGeometry.Observation evidence, double now)
        {
            if (!evidence.Valid || double.IsNaN(now) || double.IsInfinity(now)) { Reset(); return false; }
            if (!double.IsNaN(lastTime) && (now < lastTime || now - lastTime > MaximumSampleGapSeconds)) Reset();
            lastTime = now;
            if (evidence.Open)
            {
                closedSince = double.NaN;
                if (double.IsNaN(openSince)) openSince = now;
                if (now - openSince >= OpenHoldSeconds) { Armed = true; waitingForOpen = false; }
                InProgress = waitingForOpen;
                return false;
            }
            openSince = double.NaN;
            InProgress = evidence.Candidate || waitingForOpen;
            if (!Armed || !evidence.Closed) { closedSince = double.NaN; return false; }
            if (double.IsNaN(closedSince)) closedSince = now;
            if (now - closedSince < FistHoldSeconds) return false;
            Armed = false; waitingForOpen = InProgress = true; closedSince = double.NaN;
            return true;
        }
    }
}
