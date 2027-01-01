using UnityEngine;

namespace HoloSync
{
    public sealed class MockRegistrationProvider : MonoBehaviour, IRegistrationProvider
    {
        public Vector3 globalOrigin;
        public Vector3 globalEulerDegrees;
        public RegistrationStatus Status => RegistrationStatus.Valid;
        public Pose GlobalFromLocal => new Pose(globalOrigin, Quaternion.Euler(globalEulerDegrees));
    }
}
