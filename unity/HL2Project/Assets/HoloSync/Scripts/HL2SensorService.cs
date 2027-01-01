using System;
using UnityEngine;
using HoloSync;

namespace HoloSync.HL2
{
    /// <summary>Starts the existing hl2ss server inside this UWP application.</summary>
    public sealed class HL2SensorService : MonoBehaviour, ISensorWorldContextProvider
    {
        public string Status { get; private set; } = "Not initialized";
        private HL2Configuration configuration;
        private bool started;
        private float retryAt;
        private string requestedWorldId;
        private SensorWorldBinding binding;
        public SensorWorldBinding SensorWorld => binding;
        private static double DeviceNow => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;

        private void InvalidateWorld()
        {
            binding.ready = false; binding.worldId = null; binding.boundDeviceTimeSeconds = 0;
            binding.revision++;
        }
        public void BindWorld(string worldId)
        {
            requestedWorldId = worldId;
            InvalidateWorld();
            retryAt = 0;
            if (started) RefreshWorld();
        }
        public void RefreshWorld()
        {
#if HOLOSYNC_HL2SS && WINDOWS_UWP && !UNITY_EDITOR
            if (!started) return;
            try
            {
                if (!TryBindNativeWorld()) Status = "hl2ss world update unavailable";
            }
            catch (Exception ex) { InvalidateWorld(); Status = "hl2ss world update failed: " + ex.Message; }
#endif
        }
        private bool TryBindNativeWorld()
        {
#if HOLOSYNC_HL2SS && WINDOWS_UWP && !UNITY_EDITOR
            if (string.IsNullOrWhiteSpace(requestedWorldId) || !hl2ss.UpdateCoordinateSystem())
            { InvalidateWorld(); return false; }
            binding.worldId = requestedWorldId;
            binding.boundDeviceTimeSeconds = DeviceNow;
            binding.revision++;
            binding.ready = started;
            return true;
#else
            InvalidateWorld(); return false;
#endif
        }
        private void Start()
        {
            configuration = HL2Configuration.Load();
#if !HOLOSYNC_HL2SS || !WINDOWS_UWP || UNITY_EDITOR
            Status = "Native sensor plugin disabled";
            enabled = false;
#endif
        }
        private void Update()
        {
#if HOLOSYNC_HL2SS && WINDOWS_UWP && !UNITY_EDITOR
            if (!configuration.enableSensors) { Status = "Sensors disabled in config"; enabled = false; return; }
            try
            {
                if (started)
                {
                    hl2ss.CheckForErrors();
                    if (!binding.ready && Time.unscaledTime >= retryAt)
                    { retryAt = Time.unscaledTime + 1; RefreshWorld(); }
                    return;
                }
                if (Time.unscaledTime < retryAt) return;
                retryAt = Time.unscaledTime + 1;
                // Wait for a usable Unity/OpenXR coordinate system; do not silently start in another frame.
                if (!TryBindNativeWorld()) { Status = "Waiting for current OpenXR sensor world"; return; }
                hl2ss.RegisterNamedMutex(hl2ss.Device.PERSONAL_VIDEO, hl2ss.MUTEX_NAME_PV);
                hl2ss.RegisterNamedMutex(hl2ss.Device.EXTENDED_VIDEO, hl2ss.MUTEX_NAME_EV);
                hl2ss.Initialize(configuration.enableResearchMode, configuration.enablePV, false,
                    configuration.enableSpatialInput, true, false, false, false, false, false, false, false, false);
                started = true;
                binding.ready = true;
                Status = "hl2ss initialized (streams require a receiver)";
            }
            catch (Exception ex) { InvalidateWorld(); Status = "hl2ss error: " + ex.Message; Debug.LogError(Status); enabled = false; }
#endif
        }
        private void OnDisable() => InvalidateWorld();
        private void OnApplicationPause(bool paused) { if (paused) InvalidateWorld(); }
    }
}
