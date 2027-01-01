using System;
using System.Collections;
using System.Threading.Tasks;
using HoloSync;
using UnityEngine;
using UnityEngine.InputSystem;

namespace HoloSync.HL2
{
    [DefaultExecutionOrder(10000)]
    public sealed class HL2CollaborationDemo : MonoBehaviour
    {
        public SharedSceneClient client;
        public SharedSceneView view;
        public HL2HandInput hands;
        public HL2SensorService sensors;
        public FileRegistrationProvider registration;
        private PoseTelemetryReporter telemetry;
        public Transform head, panel;
        public TextMesh status;
        public HL2ControlPanel controlPanel;
        private ColorSortPanel taskPanel;
        private HL2CompactStatusPanel compactPanel;
        private HL2TrackGuidance trackGuidance;
        public bool FullInterfaceVisible { get; private set; } = true;
        private bool taskMode = true;
        public LineRenderer pointer;
        public float updateRate = 15;
        private SharedObjectState held;
        private string selected, feedback = "Point with either hand and pinch with that hand";
        private Pose offset;
        private bool busy;
        private int connectionGeneration;
        private bool heldByLeft;
        private bool pointerUsesLeft;
        private bool draggingPanel, panelPlacedByHand;
        private float panelGrabDistance;
        private Vector3 panelGrabOffset;
        private TextMesh taskTitle, sceneTitle;
        private float nextUpdate;
        private long observedRegistrationRevision = -1;
        private long observedTrackingRevision;
        private bool TrackingReady => Application.isEditor || (telemetry != null && telemetry.TrackingReady);
        private bool SpatialReady => TrackingReady && registration != null && registration.Status == RegistrationStatus.Valid;

        private IEnumerator Start()
        {
            var config = HL2Configuration.Load();
            client.serverUri = config.serverUri;
            string id = PlayerPrefs.GetString("HoloSync.DeviceId", "");
            if (string.IsNullOrEmpty(id)) { id = "hl2-" + Guid.NewGuid().ToString("N").Substring(0, 12); PlayerPrefs.SetString("HoloSync.DeviceId", id); PlayerPrefs.Save(); }
            client.deviceId = string.IsNullOrWhiteSpace(config.deviceId) ? id : config.deviceId;
            if (Application.isEditor) client.deviceId += "-editor";
            taskPanel = ColorSortPanel.Create(panel, ColorSortClient.Ensure(client));
            taskPanel.SetInteractionHint("Pinch + drag title to move | Left open / fist: full / summary");
            taskTitle = taskPanel.transform.Find("Title").GetComponent<TextMesh>();
            sceneTitle = panel.Find("Interface/Title")?.GetComponent<TextMesh>();
            var subtitle = panel.Find("Interface/Subtitle")?.GetComponent<TextMesh>();
            if (subtitle != null) HL2ControlPanel.Fit(subtitle, "PINCH TITLE TO MOVE", .215f, .0125f);
            compactPanel = HL2CompactStatusPanel.Create(panel, ColorSortClient.Ensure(client));
            trackGuidance = gameObject.AddComponent<HL2TrackGuidance>();
            trackGuidance.Initialize(taskPanel, registration, head);
            taskPanel.ModeSwitch += ToggleTaskMode;
            SetTaskMode(true);
            telemetry = GetComponent<PoseTelemetryReporter>();
            if (telemetry == null) telemetry = gameObject.AddComponent<PoseTelemetryReporter>();
            telemetry.expectedPoseFrameId = Application.isEditor ? "unity_center_eye" : "hl2_spatial_locator";
            if (!Application.isEditor)
            {
                var native = GetComponent<HL2TimestampedTrackingProvider>();
                if (native == null) native = gameObject.AddComponent<HL2TimestampedTrackingProvider>();
                telemetry.timestampedTrackingProvider = native;
            }
            telemetry.Configure(client.deviceId, head,
                config.enablePoseTelemetry ? config.poseCollectorHost : "", config.poseCollectorPort);
            telemetry.sensorWorldContextProvider = sensors;
            if (sensors != null) sensors.BindWorld(telemetry.WorldId);
            trackGuidance.ConfigureHeadsetContext(telemetry, sensors);
            telemetry.LocalWorldChanged += OnLocalWorldChanged;
            if (registration != null && !Application.isEditor)
            {
                registration.allowSynthetic = false;
                registration.ConfigureIdentity(client.deviceId, telemetry.WorldId, "hl2_spatial_locator");
            }
            client.Disconnected += Disconnected;
            if (config.connectOnStart) client.Connect();
            yield return new WaitForSeconds(1.5f);
            if (!panelPlacedByHand) PlacePanel();
        }
        private void Disconnected() { connectionGeneration++; held = null; selected = null; }
        private void OnLocalWorldChanged(string worldId)
        {
            if (sensors != null) sensors.BindWorld(worldId);
            if (registration != null && !Application.isEditor)
            {
                registration.ConfigureIdentity(client.deviceId, worldId, "hl2_spatial_locator");
                held = null;
                client.Disconnect("Local tracking world changed; reconnect for current backend alignment");
            }
        }
        private void OnDestroy()
        {
            if (trackGuidance != null) trackGuidance.enabled = false;
            if (client != null) client.Disconnected -= Disconnected;
            if (telemetry != null) telemetry.LocalWorldChanged -= OnLocalWorldChanged;
            if (taskPanel != null) taskPanel.ModeSwitch -= ToggleTaskMode;
        }
        private void OnDisable()
        {
            StopPanelDrag();
            if (trackGuidance != null && trackGuidance.Marker != null) trackGuidance.Marker.Hide();
        }
        private void OnApplicationPause(bool paused)
        {
            if (!paused) return;
            StopPanelDrag();
            client.Disconnect("Paused; Connect to resume");
        }
        public void PlacePanel()
        {
            panel.SetPositionAndRotation(head.position + head.forward * HL2ControlPanel.ViewDistance + Vector3.up * HL2ControlPanel.VerticalOffset,
                Quaternion.LookRotation(head.forward, Vector3.up));
        }
        private void Update()
        {
            ApplySpatialSafety();
            SampleInteraction();
        }
        private void LateUpdate()
        {
            ApplySpatialSafety();
            if (trackGuidance != null) trackGuidance.Refresh(FullInterfaceVisible && taskMode, TrackingReady);
        }
        private void ApplySpatialSafety()
        {
            // A loaded registration is not evidence that today's tracking sample is usable.
            // Keep connection/capture usable while blocking spatial writes immediately.
            if (!Application.isEditor && telemetry != null && telemetry.TrackingOriginUnreliable &&
                registration != null && registration.Status == RegistrationStatus.Valid)
                registration.Invalidate("Tracking origin unavailable; register recovered world again");
            long revision = registration != null ? registration.Revision : -1;
            long trackingRevision = !Application.isEditor && telemetry != null ? telemetry.TrackingRevision : 0;
            if ((held != null || busy) && client != null && client.IsReady && (!SpatialReady ||
                (observedRegistrationRevision >= 0 && (observedRegistrationRevision != revision ||
                    observedTrackingRevision != trackingRevision))))
            {
                held = null;
                selected = null;
                client.Disconnect("Tracking or registration changed; reconnect after checking spatial state");
                feedback = "Interaction cancelled; capture remains available without registration";
            }
            observedRegistrationRevision = revision;
            observedTrackingRevision = trackingRevision;
            if (view != null && view.sharedRoot != null) view.sharedRoot.gameObject.SetActive(SpatialReady);
        }
        private void SampleInteraction()
        {
            hands.Sample();
            ProcessHandInteraction();
        }
        private void ProcessHandInteraction()
        {
            if (hands.LeftFistToggle) ToggleFullInterface();
            if (!FullInterfaceVisible || hands.LeftFistInProgress)
            {
                StopPanelDrag();
                HidePointer();
                // Concealing controls must never strand a legacy virtual-object lock.
                if (held != null && !busy) _ = Run(() => Release(false));
                return;
            }
            bool usedHandRay = TryChooseHand(out Ray ray, out bool press);
            if (RoutePanelTitle(usedHandRay, ray, press)) return;
            if (taskMode)
            {
                if (usedHandRay) SampleTaskInteraction(ray, press);
                else HidePointer();
                return;
            }
            string target = null;
            HL2ActionButton button = null;
            if (usedHandRay) TryPick(ray, out target, out button);
            else HidePointer();
            pointer.enabled = usedHandRay;
            if (target != null && button == null) selected = target;
            if (usedHandRay)
            {
                pointer.SetPosition(0, ray.origin + ray.direction * .15f);
                pointer.SetPosition(1, ray.GetPoint(1));
            }
            pointer.startWidth = .004f;
            pointer.endWidth = .002f;
            pointer.startColor = pointer.endColor = (target != null || button != null) ? Color.green : Color.cyan;
            bool registered = SpatialReady;
            view.sharedRoot.gameObject.SetActive(registered);
            PresentLegacy(held != null ? "GRABBED" : button != null ? "BUTTON: " + button.action :
                target != null ? "OBJECT TARGET" : usedHandRay ? (pointerUsesLeft ? "LEFT HAND RAY" : "RIGHT HAND RAY") : "NO HAND RAY", button);
            if (!usedHandRay)
            {
                if (held != null && !busy) _ = Run(() => Release(false));
                return;
            }
            if (busy) return;
            // Network setup is needed before registration and must stay usable.
            if (button != null && (button.action == "connect" || button.action == "task") && press) { Activate(button.action); return; }
            if (!registered)
            {
                if (held != null) _ = Run(() => Release(false));
                return;
            }
            if (held != null)
            {
                bool tracked = heldByLeft ? hands.LeftTracked : hands.RightTracked;
                bool pinching = heldByLeft ? hands.LeftPinching : hands.RightPinching;
                if (!pinching || !tracked) _ = Run(() => Release(tracked));
                else if (Time.unscaledTime >= nextUpdate) { nextUpdate = Time.unscaledTime + 1 / Mathf.Max(1, updateRate); _ = Run(Move); }
                return;
            }
            if (Application.isEditor && Keyboard.current != null)
            {
                if (Keyboard.current.cKey.wasPressedThisFrame) Activate("connect");
                if (Keyboard.current.nKey.wasPressedThisFrame) Activate("create");
                if (Keyboard.current.deleteKey.wasPressedThisFrame) Activate("delete");
            }
            if (!press) return;
            if (button != null) Activate(button.action);
            else if (target != null && client.IsReady && (pointerUsesLeft ? hands.LeftTracked : hands.RightTracked))
            {
                heldByLeft = pointerUsesLeft;
                _ = Run(() => Grab(target, heldByLeft ? hands.LeftManipulationPose : hands.RightManipulationPose));
            }
        }

        private void PresentLegacy(string interaction, HL2ActionButton button)
        {
            controlPanel.Present(client.Status, client.serverUri,
                registration != null ? registration.Detail : "No registration", sensors.Status,
                Application.isEditor ? "Editor query pose" : telemetry != null ? telemetry.TrackingDetail : "Pose not initialized",
                view.States.Count, interaction, feedback, client.IsReady, SpatialReady, selected != null, busy, button);
        }

        private bool TryHitTitle(Ray ray, out float distance)
        {
            // Both full layouts share the header between the panel edge and first status row.
            var front = new Plane(panel.forward, panel.TransformPoint(new Vector3(0, 0, -.014f)));
            if (!front.Raycast(ray, out distance) || distance > 5 || Vector3.Dot(ray.direction, panel.forward) <= 0)
                return false;
            Vector3 hit = panel.InverseTransformPoint(ray.GetPoint(distance));
            return Mathf.Abs(hit.x) <= .39f && hit.y >= .242f && hit.y <= .299f;
        }

        private bool RoutePanelTitle(bool rayAvailable, Ray ray, bool press)
        {
            if (draggingPanel)
            {
                if (!rayAvailable || !(pointerUsesLeft ? hands.LeftPinching : hands.RightPinching))
                {
                    StopPanelDrag();
                    HidePointer();
                    return true;
                }
                // Keep the exact point grabbed under the ray, including motion of its origin in depth.
                panel.position = ray.GetPoint(panelGrabDistance) + panelGrabOffset;
            }
            else
            {
                if (!rayAvailable || held != null || busy || !TryHitTitle(ray, out panelGrabDistance))
                {
                    SetTitleFocus(false);
                    return false;
                }
                if (press)
                {
                    draggingPanel = panelPlacedByHand = true;
                    panelGrabOffset = panel.position - ray.GetPoint(panelGrabDistance);
                }
            }
            if (taskMode) taskPanel.Hover(default);
            else PresentLegacy(draggingPanel ? "MOVING PANEL" : "PINCH TITLE TO MOVE", null);
            SetTitleFocus(true);
            pointer.enabled = true;
            pointer.SetPosition(0, ray.GetPoint(Mathf.Min(.15f, panelGrabDistance)));
            pointer.SetPosition(1, ray.GetPoint(panelGrabDistance));
            pointer.startWidth = .004f; pointer.endWidth = .002f;
            pointer.startColor = pointer.endColor = Color.green;
            return true;
        }

        private void StopPanelDrag()
        {
            draggingPanel = false;
            SetTitleFocus(false);
        }
        private void SetTitleFocus(bool focused)
        {
            var color = focused ? Color.cyan : Color.white;
            if (taskTitle != null) taskTitle.color = color;
            if (sceneTitle != null) sceneTitle.color = color;
        }

        private bool TryChooseHand(out Ray ray, out bool press)
        {
            // A button or cube under the other hand must not take over the displayed pointer.
            if (held != null) pointerUsesLeft = heldByLeft;
            else if (!draggingPanel && (pointerUsesLeft ? !hands.LeftRayAvailable : !hands.RightRayAvailable))
                pointerUsesLeft = hands.LeftRayAvailable;
            ray = pointerUsesLeft ? hands.LeftRay : hands.RightRay;
            press = pointerUsesLeft ? hands.LeftPinchDown : hands.RightPinchDown;
            return pointerUsesLeft ? hands.LeftRayAvailable : hands.RightRayAvailable;
        }
        public void Activate(string action)
        {
            if (busy || !FullInterfaceVisible || hands != null && hands.LeftFistInProgress) return;
            if (action == "task") { SetTaskMode(true); return; }
            if (action == "connect") { if (client.IsReady) client.Disconnect(); else client.Connect(); return; }
            if (!SpatialReady) { feedback = !TrackingReady ? "Fresh tracked pose required; capture diagnostics still available" : "Registration required for editing; pose capture is already active"; return; }
            if (!client.IsReady) { feedback = "Connect to the PC server first"; return; }
            if (action == "create") _ = Run(Create);
            if (action == "delete" && selected != null) _ = Run(DeleteSelected);
        }
        private void ToggleTaskMode() => SetTaskMode(!taskMode);
        public void ToggleFullInterface()
        {
            if (held != null || busy) { feedback = "Release the shared object before folding the interface"; return; }
            StopPanelDrag();
            FullInterfaceVisible = !FullInterfaceVisible;
            // Expanding always returns to the physical color-task main screen.
            if (FullInterfaceVisible) taskMode = true;
            ApplyInterfaceVisibility();
            HidePointer();
        }
        private void HidePointer()
        {
            if (pointer != null) pointer.enabled = false;
            // Clear a previous hover without introducing any aim/raycast fallback.
            if (taskPanel != null) taskPanel.Hover(new Ray(Vector3.zero, Vector3.zero));
        }
        private void ApplyInterfaceVisibility()
        {
            if (taskPanel != null) taskPanel.gameObject.SetActive(FullInterfaceVisible && taskMode);
            if (compactPanel != null) compactPanel.gameObject.SetActive(!FullInterfaceVisible);
            Transform oldInterface = panel != null ? panel.Find("Interface") : null;
            if (oldInterface != null) oldInterface.gameObject.SetActive(FullInterfaceVisible && !taskMode);
        }
        private void SetTaskMode(bool value)
        {
            if (value != taskMode && (held != null || busy))
            { feedback = "Release the shared object before changing task mode"; return; }
            StopPanelDrag();
            taskMode = value;
            ApplyInterfaceVisibility();
        }
        private void SampleTaskInteraction(Ray ray, bool press)
        {
            bool hit = taskPanel.Hover(ray);
            pointer.enabled = true;
            pointer.SetPosition(0, ray.origin + ray.direction * .15f);
            pointer.SetPosition(1, ray.GetPoint(1.35f));
            pointer.startWidth = .004f; pointer.endWidth = .002f;
            pointer.startColor = pointer.endColor = hit ? Color.green : Color.cyan;
            if (press) taskPanel.TryActivate(ray);
            if (Application.isEditor && Keyboard.current != null && Keyboard.current.tKey.wasPressedThisFrame)
                ToggleTaskMode();
        }
        private async Task Run(Func<Task> action)
        {
            busy = true;
            try { await action(); }
            catch (Exception ex)
            {
                feedback = ex.GetType().Name + ": " + ex.Message;
                // End uncertain ownership after a failed held-object operation.
                if (held != null) client.Disconnect("Operation failed; reconnect to resync");
                Debug.LogException(ex);
            }
            finally { busy = false; }
        }
        private async Task<SceneMessage> SendCommand(SceneCommand command)
        {
            RequireSpatialReady();
            int generation = connectionGeneration;
            long registrationRevision = registration.Revision;
            long trackingRevision = !Application.isEditor && telemetry != null ? telemetry.TrackingRevision : 0;
            SceneMessage response = await client.Command(command);
            if (generation != connectionGeneration || !client.IsReady || !SpatialReady ||
                registrationRevision != registration.Revision ||
                trackingRevision != (!Application.isEditor && telemetry != null ? telemetry.TrackingRevision : 0))
            {
                client.Disconnect("Spatial context changed during operation; reconnect to resync");
                throw new InvalidOperationException("Connection, tracking or registration changed during operation");
            }
            return response;
        }
        private void RequireSpatialReady()
        {
            if (!SpatialReady) throw new InvalidOperationException("Fresh tracking and matching registration required");
        }
        private WirePose Global(Pose local, Vector3 scale)
        {
            RequireSpatialReady();
            var mapping = view.sharedRoot.GetComponent<SharedSpaceRoot>();
            if (mapping == null || !mapping.TryMapLocalToGlobal(local, out Pose global))
                throw new InvalidOperationException("Valid registration required");
            return WirePose.FromUnity(global, scale);
        }
        private async Task Create()
        {
            var response = await SendCommand(new SceneCommand { type = "create", pose = Global(
                new Pose(head.position + head.forward * 1.4f + head.right * .3f, Quaternion.identity), Vector3.one * .15f) });
            selected = response.@object.object_id;
            feedback = "Created cube to the right of your view";
        }
        private bool TryPick(Ray ray, out string target, out HL2ActionButton button)
        {
            target = view.Hit(ray);
            button = Physics.Raycast(ray, out var hit, 5) ? hit.collider.GetComponent<HL2ActionButton>() : null;
            return target != null || button != null;
        }
        private async Task Grab(string id, Pose manipulationPose)
        {
            RequireSpatialReady();
            if (!view.States.TryGetValue(id, out var state)) throw new InvalidOperationException("Object no longer exists");
            // Derive the local object pose from the current registration, not a visual
            // transform that may still belong to the previous LateUpdate.
            Pose objectLocal = SpatialConversion.Compose(SpatialConversion.Inverse(registration.GlobalFromLocal), state.pose.ToUnity());
            Pose relative = SpatialConversion.Compose(SpatialConversion.Inverse(manipulationPose), objectLocal);
            var response = await SendCommand(new SceneCommand { type = "acquire", object_id = id, expected_revision = state.revision });
            held = response.@object;
            offset = relative;
            feedback = "Hold pinch and move/rotate your " + (heldByLeft ? "left" : "right") + " hand";
        }
        private async Task Move()
        {
            if (held == null || (heldByLeft ? !hands.LeftTracked : !hands.RightTracked)) return;
            Pose manipulation = heldByLeft ? hands.LeftManipulationPose : hands.RightManipulationPose;
            var response = await SendCommand(new SceneCommand { type = "update", object_id = held.object_id,
                expected_revision = held.revision, pose = Global(SpatialConversion.Compose(manipulation, offset),
                    new Vector3(held.pose.scale[0], held.pose.scale[1], held.pose.scale[2])) });
            held = response.@object;
        }
        private async Task Release(bool commitFinal)
        {
            if (commitFinal) await Move();
            if (held == null) return;
            await SendCommand(new SceneCommand { type = "release", object_id = held.object_id, expected_revision = held.revision });
            held = null; feedback = "Released";
        }
        private async Task DeleteSelected()
        {
            await Grab(selected, heldByLeft ? hands.LeftManipulationPose : hands.RightManipulationPose);
            await SendCommand(new SceneCommand { type = "delete", object_id = held.object_id, expected_revision = held.revision });
            held = null; selected = null; feedback = "Deleted";
        }
    }
}
