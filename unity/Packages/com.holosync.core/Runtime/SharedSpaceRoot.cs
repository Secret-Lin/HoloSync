using UnityEngine;

namespace HoloSync
{
    public sealed class SharedSpaceRoot : MonoBehaviour
    {
        [SerializeField] private MonoBehaviour registrationProvider;
        private IRegistrationProvider provider;

        private void Awake()
        {
            provider = registrationProvider as IRegistrationProvider;
            if (provider == null)
            {
                Debug.LogError("Assign an IRegistrationProvider to SharedSpaceRoot.", this);
                enabled = false;
            }
        }

        public void SetRegistrationProvider(MonoBehaviour component)
        {
            registrationProvider = component;
            provider = component as IRegistrationProvider;
            enabled = provider != null;
            if (provider == null)
                Debug.LogError("Assigned component does not implement IRegistrationProvider.", this);
        }

        public bool TryMapLocalToGlobal(Pose localPose, out Pose globalPose)
        {
            globalPose = Pose.identity;
            if (provider == null || provider.Status != RegistrationStatus.Valid) return false;
            // Use the current registration directly, even before LateUpdate has
            // applied a newly loaded registration to the visual root transform.
            globalPose = SpatialConversion.Compose(provider.GlobalFromLocal, localPose);
            return true;
        }

        private void LateUpdate()
        {
            if (provider == null || provider.Status != RegistrationStatus.Valid) return;
            Pose localFromGlobal = SpatialConversion.Inverse(provider.GlobalFromLocal);
            transform.SetPositionAndRotation(localFromGlobal.position, localFromGlobal.rotation);
            transform.localScale = Vector3.one;
        }
    }
}
