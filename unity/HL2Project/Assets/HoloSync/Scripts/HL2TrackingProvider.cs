using System.Diagnostics;
using UnityEngine;
using UnityEngine.XR;

namespace HoloSync.HL2
{
    public sealed class HL2TrackingProvider : MonoBehaviour, ITrackingProvider
    {
        public Transform head;
        public bool TryGetLocalPose(out Pose pose, out double captureTimeSeconds)
        {
            pose = new Pose(head.position, head.rotation);
            // Local monotonic query time, NOT a sensor exposure timestamp.
            captureTimeSeconds = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;
            return InputDevices.GetDeviceAtXRNode(XRNode.Head).TryGetFeatureValue(CommonUsages.isTracked, out bool tracked) && tracked;
        }
    }
}
