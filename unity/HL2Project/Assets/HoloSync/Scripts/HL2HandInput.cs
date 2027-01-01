using Microsoft.MixedReality.OpenXR;
using UnityEngine.XR.OpenXR.Features.Interactions;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.Utilities;
using UnityEngine.XR;

namespace HoloSync.HL2
{
    public sealed class HL2HandInput : MonoBehaviour
    {
        public Transform head;
        public bool RightPinching { get; private set; }
        public bool RightPinchDown { get; private set; }
        public bool RightTracked { get; private set; }
        public bool RightRayAvailable { get; private set; }
        public Ray RightRay { get; private set; }
        public Pose RightManipulationPose { get; private set; }
        public bool LeftPinching { get; private set; }
        public bool LeftPinchDown { get; private set; }
        public bool LeftTracked { get; private set; }
        public bool LeftRayAvailable { get; private set; }
        public Ray LeftRay { get; private set; }
        public Pose LeftManipulationPose { get; private set; }
        public bool LeftFist { get; private set; }
        public bool LeftFistToggle { get; private set; }
        public bool LeftFistInProgress { get; private set; }
        public bool Pinching => RightPinching || LeftPinching;
        private bool wasLeftPinching, wasRightPinching;
        private bool leftPinchArmed, rightPinchArmed;
        private readonly HL2FistToggleGate fistGate = new HL2FistToggleGate();
        private readonly Vector3[] fistPoints = new Vector3[16];
        private static readonly HandJoint[] FistJoints = {
            HandJoint.IndexProximal, HandJoint.IndexIntermediate, HandJoint.IndexDistal, HandJoint.IndexTip,
            HandJoint.MiddleProximal, HandJoint.MiddleIntermediate, HandJoint.MiddleDistal, HandJoint.MiddleTip,
            HandJoint.RingProximal, HandJoint.RingIntermediate, HandJoint.RingDistal, HandJoint.RingTip,
            HandJoint.LittleProximal, HandJoint.LittleIntermediate, HandJoint.LittleDistal, HandJoint.LittleTip };
        private readonly HandJointLocation[] right = new HandJointLocation[HandTracker.JointCount];
        private readonly HandJointLocation[] left = new HandJointLocation[HandTracker.JointCount];

        private static MicrosoftHandInteraction.HoloLensHand FindDevice(string handUsage)
        {
            foreach (UnityEngine.InputSystem.InputDevice device in InputSystem.devices)
            {
                var holoLensHand = device as MicrosoftHandInteraction.HoloLensHand;
                if (holoLensHand == null) continue;
                var expectedUsage = new InternedString(handUsage);
                for (int i = 0; i < device.usages.Count; i++)
                    if (device.usages[i] == expectedUsage) return holoLensHand;
            }
            return null;
        }

        private static void SampleHand(MicrosoftHandInteraction.HoloLensHand device, HandTracker tracker,
            HandJointLocation[] joints, ref bool wasPinching, ref bool pinchArmed, out bool located,
            out bool tracked, out bool pinch, out bool pinchDown, out bool rayAvailable, out Ray ray, out Pose manipulation)
        {
            located = tracker.TryLocateHandJoints(FrameTime.OnUpdate, joints);
            tracked = located && joints[(int)HandJoint.Palm].IsTracked &&
                HL2FistGeometry.Finite(joints[(int)HandJoint.Palm].Pose.position) &&
                HL2FistGeometry.Finite(joints[(int)HandJoint.Palm].Pose.rotation);
            manipulation = tracked ? joints[(int)HandJoint.Palm].Pose : Pose.identity;

            // XR_MSFT_hand_interaction supplies an independent aim space and select action.
            // Grip and joint tracking are only needed to manipulate objects or classify a fist.
            ray = default;
            rayAvailable = false;
            if (device != null)
            {
                var aim = device.pointer.ReadValue();
                rayAvailable = TryAimRay(aim.isTracked, aim.trackingState, aim.position, aim.rotation, out ray);
            }
            bool rawPinch = rayAvailable && device.selectPressed.isPressed;
            // Reacquiring an already-held select never becomes a fresh click.
            if (!rayAvailable) pinchArmed = false;
            else if (!rawPinch) pinchArmed = true;
            pinch = rawPinch && pinchArmed;
            pinchDown = pinch && !wasPinching;
            wasPinching = pinch;
        }

        public static bool TryAimRay(bool tracked, InputTrackingState state, Vector3 position,
            Quaternion orientation, out Ray ray)
        {
            ray = default;
            const InputTrackingState required = InputTrackingState.Position | InputTrackingState.Rotation;
            if (!tracked || (state & required) != required || !HL2FistGeometry.Finite(position)
                || !HL2FistGeometry.Finite(orientation)) return false;
            ray = new Ray(position, orientation.normalized * Vector3.forward);
            return true;
        }

        public void Sample()
        {
            if (Application.isEditor)
            {
                RightTracked = true;
                RightPinching = Keyboard.current != null && Keyboard.current.spaceKey.isPressed;
                RightPinchDown = RightPinching && !wasRightPinching;
                wasRightPinching = RightPinching;
                RightManipulationPose = new Pose(head.position + head.forward * .5f, head.rotation);
                RightRay = new Ray(head.position, head.forward);
                RightRayAvailable = true;
                LeftTracked = LeftRayAvailable = LeftPinching = LeftPinchDown = false;
                bool fist = Keyboard.current != null && Keyboard.current.fKey.isPressed;
                var sample = new HL2FistGeometry.Observation(true, !fist, fist, fist);
                LeftFist = fist;
                LeftFistToggle = fistGate.Observe(sample, Time.unscaledTimeAsDouble);
                LeftFistInProgress = fistGate.InProgress;
            }
            else
            {
                SampleHand(FindDevice(UnityEngine.InputSystem.CommonUsages.RightHand), HandTracker.Right, right,
                    ref wasRightPinching, ref rightPinchArmed, out _, out bool rightTracked, out bool rightPinching, out bool rightDown,
                    out bool rightRayAvailable, out Ray rightRay, out Pose rightPose);
                RightTracked = rightTracked; RightPinching = rightPinching; RightPinchDown = rightDown;
                RightRayAvailable = rightRayAvailable; RightRay = rightRay; RightManipulationPose = rightPose;
                SampleHand(FindDevice(UnityEngine.InputSystem.CommonUsages.LeftHand), HandTracker.Left, left,
                    ref wasLeftPinching, ref leftPinchArmed, out bool leftLocated, out bool leftTracked, out bool leftPinching, out bool leftDown,
                    out bool leftRayAvailable, out Ray leftRay, out Pose leftPose);
                LeftTracked = leftTracked; LeftPinching = leftPinching; LeftPinchDown = leftDown;
                LeftRayAvailable = leftRayAvailable; LeftRay = leftRay; LeftManipulationPose = leftPose;
                var evidence = SampleFist(leftLocated);
                LeftFist = evidence.Valid && evidence.Closed;
                LeftFistToggle = fistGate.Observe(evidence, Time.unscaledTimeAsDouble);
                LeftFistInProgress = fistGate.InProgress;
                if (!evidence.Valid || LeftFistInProgress)
                {
                    LeftPinching = LeftPinchDown = false;
                    wasLeftPinching = false;
                    leftPinchArmed = false;
                }
            }
        }

        private HL2FistGeometry.Observation SampleFist(bool located)
        {
            if (!located || !left[(int)HandJoint.Palm].IsTracked) return default;
            for (int i = 0; i < FistJoints.Length; i++)
            {
                var joint = left[(int)FistJoints[i]];
                if (!joint.IsTracked) return default;
                fistPoints[i] = joint.Pose.position;
            }
            return HL2FistGeometry.Classify(left[(int)HandJoint.Palm].Pose.position, fistPoints);
        }

        private void ResetInput()
        {
            fistGate.Reset();
            LeftFist = LeftFistToggle = LeftFistInProgress = false;
            LeftPinching = LeftPinchDown = RightPinching = RightPinchDown = false;
            LeftTracked = RightTracked = LeftRayAvailable = RightRayAvailable = false;
            wasLeftPinching = wasRightPinching = leftPinchArmed = rightPinchArmed = false;
        }
        private void OnDisable() => ResetInput();
        private void OnApplicationPause(bool paused) { if (paused) ResetInput(); }
    }
}
