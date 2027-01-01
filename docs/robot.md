# Robot integration boundary

The Windows application owns observation, task review, registration and the preview. The Ubuntu guest owns the Flexiv RDK connection and local motion loop. The headset only submits task input. The digital twin and the headset preview do not provide a safety-rated stop or protective separation.

## What the checkout contains

| Component | Source and responsibility |
| --- | --- |
| Host | [Stack9](../tools/rizon_stack9.py), [Quest operator](../tools/rizon_stack9_quest.py), [session](../tools/rizon_stack9_session.py) and [station route](../tools/rizon_station_route.py) |
| Guest | [ROS 2 state reader](../robot/ros2/holosync_rizon_state), [manual session](../robot/freedrive) and [persistent motion process](../robot/three_pick) |
| Geometry | [Arm](../holosync/twin_arm.py), [tool](../holosync/twin_tool.py), [trajectory checks](../holosync/stack9_twin.py) and [station binding](../holosync/stack9_station_profile.py) |

The integration is for a reviewed Rizon 4 station. Source-level geometry, tool assumptions, motion constants, waypoint templates and reference digests describe that implementation. Private measurements and approvals are absent. A new workcell requires engineering and validation on **both** hosts. No published configuration authorizes motion.

## Private dependencies

* The reference guest used Ubuntu 20.04, ROS 2 Foxy and Flexiv RDK 0.8 for x86-64. Obtain the matching RDK from Flexiv. The guest build files expect the headers and library under the deployment account's `colcon_ws/utils/flexiv_rdk`. The ROS package supports the `FLEXIV_RDK_ROOT` CMake option.
* The host kinematic model expects `from_ubuntu/flexiv_rdk/resources/flexiv_rizon4_kinematics.urdf` and matching `resources/meshes/rizon4/visual/link{0..7}.obj` and `collision/link{0..7}.stl` under the same mesh root. The mesh set must match the model used for verification.
* The optional stopped-review hand diagnostic expects compatible OpenPose weights as described by [stack9_hand_evidence.py](../holosync/stack9_hand_evidence.py). It cannot clear an obstacle by itself.
* Keep station inputs outside public version control. They include `configs/station.local.json`, sensor and tool registrations, the accepted survey, the private layout selected by the launcher, calibration witnesses and associated records. The surveyed four-site layout uses `configs/rgb_stack12.surveyed.station01.json`. The earlier between-tags workflow also needs an S1 witness session. Supply its path with `--s1-session`.

## Provisioning checklist

1. Use a separate private deployment copy. Replace the documentation network `198.51.100.0/24`, three example MAC addresses, `holosync-guest` VM name, `operator` account and `Rizon 4-EXAMPLE` serial with reviewed values. These checks span the Python launchers, C++ programs, guest shell scripts, installer and fixtures. Keep the checks consistent. Rebuild and retest after changes.
2. The SSH connection uses a separate management interface, a pinned host key and an identity path. The host expects `identity-path.txt` and `known_hosts` under `artifacts/ubuntu_transfer/round1/vm/`. Keep key material private. Review the management adapter name and fallback address record in [rizon_vm.py](../tools/rizon_vm.py).
3. Build the ROS package in the guest's private `holosync_ws`. The scripts expect `freedrive/` and `three_pick/` beneath that workspace and [check_rizon.sh](../robot/ros2/check_rizon.sh) under `freedrive/`. The three-pick installer alone does not provision the VM, network, state reader or manual session.
4. Recommission frame transforms, TCP, payload, gripper IO, finger geometry, workspace, Home trajectory, collision model, thresholds and controller protections with a qualified operator. A change in tools, mount, base, layout or tracking world can invalidate the review. Do not reuse another station's approval or replace a failed check with a synthetic example.
5. Verify the offline fixtures, current registrations, stopped-state handling and supervised preflight before considering physical use. The public examples end at the [non-motion preflight](deployment.md). Operation on hardware requires a site-specific reviewed procedure.
