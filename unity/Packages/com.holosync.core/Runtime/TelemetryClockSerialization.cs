using System;
using UnityEngine;

namespace HoloSync
{
    /// <summary>
    /// Canonical JSON value for a sampled device timestamp. JsonUtility may
    /// quantize a double; exact reply matching therefore uses the wire value,
    /// while the original sample and signed quantization remain auditable.
    /// </summary>
    public static class TelemetryClockSerialization
    {
        [Serializable] private sealed class Stamp { public double device_send; }

        public static double Canonicalize(double sampled, out double quantizationSeconds)
        {
            if (!TrackingSampleHealth.Finite(sampled) || sampled < 0)
                throw new ArgumentOutOfRangeException(nameof(sampled));
            double current = sampled;
            for (int iteration = 0; iteration < 8; iteration++)
            {
                string json = JsonUtility.ToJson(new Stamp { device_send = current });
                double decoded = JsonUtility.FromJson<Stamp>(json).device_send;
                if (!TrackingSampleHealth.Finite(decoded) || decoded < 0)
                    throw new FormatException("Clock timestamp is not finite after JSON serialization");
                if (decoded == current)
                {
                    quantizationSeconds = current - sampled;
                    return current;
                }
                current = decoded;
            }
            throw new FormatException("Clock timestamp JSON roundtrip did not stabilize");
        }
    }
}
